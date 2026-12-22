"""agentic_sim core: deterministic, stateful tool simulators + the call executor shared by SFT generation, RL and eval.

A Domain owns a mutable state seeded from an integer seed (random.Random(seed) -> identical state on every machine / Python >= 3.8).
Its tools are plain Python methods. Their JSON schemas are built per episode from a `variant` (style of tool names, ids and parameter
names), so the same operation appears under several names and the model has to read the schema.

Sim = the executor for one episode: (domains, variant) -> exposed tool list, and call(name, args) -> result dict. It validates the call
against the schema exactly like a typed API would (unknown tool, missing required param, wrong type, unknown param -> error result) and
tracks whether the state changed (`mutated`), so callers can tell a no-op duplicate from a legitimate re-read.

Results are dicts rendered with `dumps` (compact JSON, stable key order) inside <tool_response> blocks.
"""
import copy, hashlib, json, random, re

ID_STYLES = ("{p}_{n}", "{P}-{n:04d}", "{p}{n}")
# names the tool-name options could otherwise produce: functions of the BFCL multi-turn API classes, and list_contacts (no generated tool uses one of these names)
BANNED = {"add_contact", "list_users", "send_message", "create_ticket", "get_ticket", "close_ticket", "edit_ticket", "resolve_ticket", "ls", "cd", "mkdir",
          "cat", "mv", "rm", "touch", "find", "grep", "wc", "list_contacts", "delete_message"}


def dumps(o): return json.dumps(o, ensure_ascii=False, default=lambda x: sorted(map(str, x)) if isinstance(x, (set, frozenset)) else str(x))


def h64(s): return int.from_bytes(hashlib.blake2b(str(s).encode(), digest_size=8).digest(), "little")


def _jdefault(o):   # model-emitted arguments can parse (ast.literal_eval) to sets / tuples / bytes: canonicalize, never crash
    if isinstance(o, (set, frozenset)): return sorted(map(str, o))
    return str(o)


def canon_json(o): return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_jdefault)


class ToolError(Exception):
    """raised inside a tool implementation -> {"error": msg, **extra} result (state untouched)."""

    def __init__(self, msg, **extra):
        super().__init__(msg); self.extra = extra


JT = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def P(name, typ, desc, required=True, enum=None, items=None, default=None):
    d = dict(name=name, type=typ, description=desc, required=required)
    if enum: d["enum"] = list(enum)
    if items: d["items"] = items
    if default is not None: d["default"] = default
    return d


class Tool:
    """canonical tool: `key` (stable id used by planners), exposed `name`, description, params [P(...)], fn(**args) -> dict, mutating."""

    def __init__(self, key, name, desc, params, fn, mutating):
        self.key, self.name, self.desc, self.params, self.fn, self.mutating = key, name, desc, params, fn, mutating

    def schema(self):
        props = {}
        for p in self.params:
            d = {"type": p["type"], "description": p["description"]}
            for k in ("enum", "items", "default"):
                if k in p: d[k] = p[k]
            props[p["name"]] = d
        return dict(name=self.name, description=self.desc,
                    parameters=dict(type="object", properties=props, required=[p["name"] for p in self.params if p["required"]]))


def _type_ok(v, t):
    if t == "string": return isinstance(v, str)
    if t == "integer": return isinstance(v, int) and not isinstance(v, bool) or (isinstance(v, float) and v.is_integer())
    if t == "number": return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "boolean": return isinstance(v, bool)
    if t == "array": return isinstance(v, list)
    if t == "object": return isinstance(v, dict)
    return True


class Domain:
    """subclass: NAME, build(rng) (seed the state), make_tools(v) -> [Tool], canon() -> JSON-able state for goal matching."""
    NAME = "base"

    def __init__(self, seed, variant=0):
        self.seed, self.variant = seed, variant
        self.rng = random.Random(h64(f"{self.NAME}|{seed}"))
        self.vr = random.Random(h64(f"{self.NAME}|v|{variant}"))
        self.id_style = ID_STYLES[variant % len(ID_STYLES)]
        self.counter = {}
        self.build(self.rng)
        self.tools = self.make_tools(self.vr)

    # ---- ids: random numeric part (not 1..k) so the model must COPY ids from results
    def new_id(self, prefix):
        used = self.counter.setdefault(prefix, set())
        while True:
            n = self.rng.randint(100, 9999)
            if n not in used: used.add(n); break
        return self.id_style.format(p=prefix, P=prefix.upper(), n=n)

    def pick(self, opts):
        """per-variant choice of a surface form (tool name, param name). Names of BFCL multi-turn API functions are never used."""
        opts = [o for o in opts if o not in BANNED] or opts
        return opts[self.vr.randrange(len(opts))]

    def build(self, rng): raise NotImplementedError

    def make_tools(self, vr): raise NotImplementedError

    def canon(self): raise NotImplementedError

    def tool(self, key): return next(t for t in self.tools if t.key == key)


class Sim:
    """executor over one or more domains: the one that the task is about, and others whose tools are only listed"""

    def __init__(self, domains):
        self.domains = domains
        self.by_name = {}
        for d in domains:
            for t in d.tools:
                assert t.name not in self.by_name, f"tool name clash {t.name}"
                self.by_name[t.name] = (d, t)
        self.n_calls = 0; self.version = 0       # version increments on every state change

    def tool_schemas(self): return [t.schema() for d in self.domains for t in d.tools]

    def name_of(self, dom, key):
        d = next(x for x in self.domains if x.NAME == dom) if isinstance(dom, str) else dom
        return d.tool(key).name

    def canon(self): return {d.NAME: d.canon() for d in self.domains}

    def call(self, name, args):
        """-> (result dict, changed: bool). Never raises."""
        self.n_calls += 1
        if name not in self.by_name:
            return {"error": f"unknown function '{name}'"}, False
        d, t = self.by_name[name]
        if not isinstance(args, dict): return {"error": "arguments must be an object"}, False
        names = {p["name"]: p for p in t.params}
        for k in args:
            if k not in names: return {"error": f"{name}: unexpected parameter '{k}'"}, False
        kw = {}
        for p in t.params:
            if p["name"] not in args or args[p["name"]] is None:
                if p["required"]: return {"error": f"{name}: missing required parameter '{p['name']}'"}, False
                continue
            v = args[p["name"]]
            if p["type"] == "number" and isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v.strip()): v = float(v)
            if p["type"] == "integer" and isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()): v = int(v)
            if p["type"] == "integer" and isinstance(v, float) and v.is_integer(): v = int(v)
            if not _type_ok(v, p["type"]): return {"error": f"{name}: parameter '{p['name']}' must be {p['type']}"}, False
            if "enum" in p and v not in p["enum"]:
                return {"error": f"{name}: invalid value {dumps(v)} for '{p['name']}'; allowed: {', '.join(map(str, p['enum']))}"}, False
            kw[p["name"]] = v
        before = canon_json(d.canon()) if t.mutating else None
        snap = copy.deepcopy(d.__dict__.get("state")) if t.mutating else None
        try:
            res = t.fn(**kw)
        except ToolError as e:
            if snap is not None: d.state = snap
            return {"error": str(e), **e.extra}, False
        changed = t.mutating and canon_json(d.canon()) != before
        if changed: self.version += 1
        return res, changed
