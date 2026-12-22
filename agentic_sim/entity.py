"""Entity-collection domains: one record type per domain (id, name, typed fields) + search / get / create / delete / setters, and the
generic task templates that run on any of them. Domain-specific behaviour (custom tools, extra tasks) is added by subclasses
(domains_entity.py). Surface forms (tool names, id / query parameter names, per-field setters vs one update tool, id format) vary
with the episode variant.
"""
import copy
from .core import Domain, Tool, ToolError, P, dumps
from .planner import fmt


class Skip(Exception):
    """template not applicable to this domain / state."""


class F:
    def __init__(self, name, kind, phrase=None, choices=None, lo=None, hi=None, settable=False, show=False, pool=None, unit="", create=False,
                 filt=False):
        self.name, self.kind, self.phrase = name, kind, phrase or name.replace("_", " ")
        self.choices, self.lo, self.hi, self.settable, self.show, self.pool, self.unit = choices, lo, hi, settable, show, pool, unit
        self.create, self.filt = create, filt

    @property
    def jtype(self): return {"enum": "string", "int": "integer", "num": "number", "text": "string", "bool": "boolean", "date": "string"}[self.kind]

    def rand(self, rng):
        k = self.kind
        if k == "enum": return rng.choice(self.choices)
        if k == "int": return rng.randint(self.lo, self.hi)
        if k == "num": return round(rng.uniform(self.lo, self.hi), 2)
        if k == "bool": return rng.random() < 0.5
        if k == "date": return f"2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        if k == "text": return rng.choice(self.pool)
        raise ValueError(k)

    def other(self, rng, cur):
        for _ in range(50):
            v = self.rand(rng)
            if v != cur: return v
        raise Skip("no other value")


def _norm(s): return str(s).strip().lower()


class EntityDomain(Domain):
    NOUN, NOUNS, IDP = "item", "items", "it"
    NAMES = []
    N = (6, 11)
    FIELDS = []
    CAN_CREATE, CAN_DELETE = True, True
    NAME_PHRASE = "name"

    # ------------------------------------------------------------------ state
    def build(self, rng):
        n = rng.randint(*self.N)
        names = rng.sample(self.NAMES, min(n, len(self.NAMES)))
        self.state = dict(recs={})
        for nm in names:
            r = dict(id=self.new_id(self.IDP), name=nm)
            for f in self.FIELDS: r[f.name] = f.rand(rng)
            self.state["recs"][r["id"]] = r
        self.build_extra(rng)
        self.initial_ids = set(self.state["recs"])

    def build_extra(self, rng): pass

    def canon(self):
        new = {i: "new:" + r["name"] for i, r in self.state["recs"].items() if i not in self.initial_ids}
        def sub(v): return new.get(v, v) if isinstance(v, str) else v
        recs = sorted((dict({k: sub(v) for k, v in r.items()}) for r in self.state["recs"].values()), key=lambda r: dumps(r))
        return dict(recs=recs, **self.canon_extra(sub))

    def canon_extra(self, sub): return {}

    @property
    def recs(self): return self.state["recs"]

    def fld(self, name): return next(f for f in self.FIELDS if f.name == name)

    def by_name(self, name): return next((r for r in self.recs.values() if r["name"] == name), None)

    def _get(self, rid):
        r = self.recs.get(rid)
        if r is None: raise ToolError(f"no {self.NOUN} with id {rid}")
        return r

    # ------------------------------------------------------------------ tools
    def make_tools(self, vr):
        n, ns = self.NOUN.replace(" ", "_"), self.NOUNS.replace(" ", "_")
        self.idp = self.pick([f"{n}_id", "id"])
        self.qp = self.pick(["query", "name", "keyword", "search_text"])
        self.setter_style = self.pick(["field", "update"]) if any(f.settable for f in self.FIELDS) else "none"
        filt = [f for f in self.FIELDS if f.filt]
        T = []
        sp = [P(self.qp, "string", f"text to match against the {self.NOUN} {self.NAME_PHRASE} (case-insensitive substring)", required=False)]
        sp += [P(f.name, f.jtype, f"only return {self.NOUNS} with this {f.phrase}", required=False, enum=f.choices if f.kind == "enum" else None)
               for f in filt]
        T.append(Tool("search", self.pick([f"search_{ns}", f"find_{ns}", f"list_{ns}", f"query_{ns}"]),
                      f"Search {self.NOUNS}. Returns matching {self.NOUNS} with their ids" + (", " + ", ".join(f.phrase for f in self.FIELDS if f.show) if any(f.show for f in self.FIELDS) else "") + ".",
                      sp, self._search, False))
        T.append(Tool("get", self.pick([f"get_{n}", f"{n}_details", f"fetch_{n}", f"show_{n}"]), f"Get every field of one {self.NOUN} by id.",
                      [P(self.idp, "string", f"the {self.NOUN} id")], self._get_tool, False))
        if self.CAN_CREATE:
            cp = [P("name", "string", f"{self.NAME_PHRASE} of the new {self.NOUN}")]
            for f in self.FIELDS:
                if f.create or f.settable:
                    cp.append(P(f.name, f.jtype, f.phrase + (f" ({f.lo}-{f.hi})" if f.kind == "int" and f.settable else ""), required=f.create,
                                enum=f.choices if f.kind == "enum" else None))
            T.append(Tool("create", self.pick([f"create_{n}", f"add_{n}", f"new_{n}", f"register_{n}"]), f"Create a {self.NOUN}. Returns the new record with its id.",
                          cp, self._create, True))
        if self.CAN_DELETE:
            T.append(Tool("delete", self.pick([f"delete_{n}", f"remove_{n}", f"drop_{n}"]), f"Delete a {self.NOUN} by id.",
                          [P(self.idp, "string", f"the {self.NOUN} id")], self._delete, True))
        if self.setter_style == "field":
            for f in self.FIELDS:
                if not f.settable: continue
                T.append(Tool(f"set:{f.name}", self.pick([f"set_{n}_{f.name}", f"update_{n}_{f.name}", f"change_{n}_{f.name}"]),
                              f"Change the {f.phrase} of a {self.NOUN}.",
                              [P(self.idp, "string", f"the {self.NOUN} id"),
                               P(f.name, f.jtype, f"new {f.phrase}" + (f" ({f.lo}-{f.hi})" if f.kind == "int" else ""), enum=f.choices if f.kind == "enum" else None)],
                              (lambda f: lambda **a: self._update(a.pop(self.idp), {f.name: a[f.name]}))(f), True))
        elif self.setter_style == "update":
            up = [P(self.idp, "string", f"the {self.NOUN} id")]
            up += [P(f.name, f.jtype, f"new {f.phrase}" + (f" ({f.lo}-{f.hi})" if f.kind == "int" else ""), required=False, enum=f.choices if f.kind == "enum" else None)
                   for f in self.FIELDS if f.settable]
            T.append(Tool("update", self.pick([f"update_{n}", f"edit_{n}", f"modify_{n}"]), f"Update one or more fields of a {self.NOUN}; omitted fields are left unchanged.",
                          up, lambda **a: self._update(a.pop(self.idp), a), True))
        T += self.extra_tools(vr)
        return T

    def extra_tools(self, vr): return []

    def summary(self, r): return dict(id=r["id"], name=r["name"], **{f.name: r[f.name] for f in self.FIELDS if f.show})

    def _search(self, **a):
        q = a.pop(self.qp, None)
        out = []
        for r in sorted(self.recs.values(), key=lambda r: r["name"]):
            if q is not None and _norm(q) not in _norm(r["name"]): continue
            if any(_norm(r[k]) != _norm(v) for k, v in a.items()): continue
            out.append(self.summary(r))
        return {"results": out, "count": len(out)}

    def _get_tool(self, **a): return {self.NOUN.replace(" ", "_"): copy.deepcopy(self._get(a[self.idp]))}

    def _create(self, **a):
        ex = self.by_name(a["name"])
        if ex: raise ToolError(f"a {self.NOUN} named '{a['name']}' already exists", id=ex["id"])
        self._validate(a)
        r = dict(id=self.new_id(self.IDP), name=a["name"])
        for f in self.FIELDS: r[f.name] = a[f.name] if f.name in a else self.default_of(f)
        self.recs[r["id"]] = r
        return {"created": copy.deepcopy(r)}

    def default_of(self, f):
        return {"enum": f.choices[0] if f.choices else None, "int": f.lo, "num": 0.0, "bool": False, "text": "", "date": "2027-01-01"}[f.kind]

    def _delete(self, **a):
        r = self._get(a[self.idp]); del self.recs[r["id"]]
        return {"deleted": r["id"], "name": r["name"]}

    def _validate(self, a):
        for k, v in a.items():
            f = next((x for x in self.FIELDS if x.name == k), None)
            if f is not None and f.kind == "int" and f.lo is not None and not (f.lo <= v <= f.hi):
                raise ToolError(f"{k} must be between {f.lo} and {f.hi}")

    def _update(self, rid, vals):
        r = self._get(rid)
        if not vals: raise ToolError("nothing to update: pass at least one field")
        self._validate(vals)
        diff = {k: v for k, v in vals.items() if r.get(k) != v}
        if not diff:
            k, v = next(iter(vals.items()))
            return {"ok": True, "changed": False, "message": f"{self.NOUN} {rid} already has {k} = {fmt(v)}"}
        prev = {k: r[k] for k in diff}; r.update(diff)
        return {"ok": True, "changed": True, "id": rid, "updated": diff, "previous": prev}

    # ------------------------------------------------------------------ planner helpers
    def set_call(self, rid, field, value):
        if self.setter_style == "field": return (self, f"set:{field}", {self.idp: rid, field: value})
        return (self, "update", {self.idp: rid, field: value})

    def settable(self): return [f for f in self.FIELDS if f.settable]

    def tasks(self): return GENERIC + self.extra_tasks()

    def extra_tasks(self): return []


# ====================================================================== generic task templates
# each: fn(D, Pl, rng) -> focus dict(id, name, known={field: value}) | None, or raise Skip when not applicable
def _pick_rec(D, rng): return rng.choice(sorted(D.recs.values(), key=lambda r: r["id"]))


def _find(D, Pl, name, rng, partial_ok=True):
    """search by (sometimes partial) name -> the exact-name hit (read from the RESULT) or None."""
    q = name
    if partial_ok and rng.random() < 0.3 and " " in name: q = name.split()[rng.randrange(len(name.split()))]
    if rng.random() < 0.3: q = q.lower()
    r = Pl.call(D, "search", **{D.qp: q})
    hit = next((x for x in r.get("results", []) if x["name"] == name), None)
    return hit, r


def _say(rng, opts, **kw): return rng.choice(opts).format(**kw)


def t_lookup(D, Pl, rng):
    e = _pick_rec(D, rng); f = rng.choice(D.FIELDS)
    Pl.user(_say(rng, ["What is the {f} of the {noun} called {name}?", "Can you tell me the {f} of {name}?", "Look up {name} and tell me its {f}.",
                       "I need the {f} for the {noun} '{name}'.", "{name}: what's its {f}?"], f=f.phrase, noun=D.NOUN, name=e["name"]))
    hit, _ = _find(D, Pl, e["name"], rng)
    if f.name in hit: val = hit[f.name]
    else: val = Pl.call(D, "get", **{D.idp: hit["id"]})[D.NOUN.replace(" ", "_")][f.name]
    Pl.answer(_say(rng, ["The {f} of {name} is {v}{u}.", "{name} has {f} {v}{u}.", "{name} ({id}): {f} = {v}{u}."],
                   f=f.phrase, name=e["name"], v=fmt(val), u=f.unit, id=hit["id"]), keys=[val])
    return dict(id=hit["id"], name=e["name"], known={f.name: val})


def t_set(D, Pl, rng, noop=False, err=False):
    fs = [f for f in D.settable() if (f.kind == "enum" or not err)]
    if not fs: raise Skip("no settable")
    e = _pick_rec(D, rng); f = rng.choice(fs)
    v = e[f.name] if noop else f.other(rng, e[f.name])
    said = v
    if err:
        if not isinstance(v, str) or v.upper() == v: raise Skip("err")
        said = rng.choice([v.upper(), v.capitalize()])
        if said == v: said = v.upper()
    Pl.user(_say(rng, ["Set the {f} of {name} to {v}.", "Please change {name}'s {f} to {v}.", "Update the {noun} {name}: {f} should be {v}.",
                       "Make the {f} of the {noun} '{name}' {v}."], f=f.phrase, name=e["name"], v=fmt(said), noun=D.NOUN))
    hit, _ = _find(D, Pl, e["name"], rng)
    rid = hit["id"]
    if noop and f.name in hit and rng.random() < 0.5:
        Pl.answer(_say(rng, ["{name} already has {f} {v}; nothing to change.", "No change needed: the {f} of {name} is already {v}."],
                       name=e["name"], f=f.phrase, v=fmt(v)), keys=[v])
        return dict(id=rid, name=e["name"], known={f.name: v})
    if noop and rng.random() < 0.4:
        g = Pl.call(D, "get", **{D.idp: rid})[D.NOUN.replace(" ", "_")]
        assert g[f.name] == v
        Pl.answer(_say(rng, ["{name} already has {f} {v}; I left it as is.", "The {f} of {name} is already {v}, so no update was needed."],
                       name=e["name"], f=f.phrase, v=fmt(v)), keys=[v])
        return dict(id=rid, name=e["name"], known={k: g[k] for k in g})
    if err:
        r = Pl.par([D.set_call(rid, f.name, said)])[0]
        assert "error" in r, r
    r = Pl.par([D.set_call(rid, f.name, v)])[0]
    assert "error" not in r, r
    if r.get("changed") is False:
        Pl.answer(_say(rng, ["{name} already had {f} {v}, so nothing changed.", "No change: {name}'s {f} was already {v}."],
                       name=e["name"], f=f.phrase, v=fmt(v)), keys=[v])
    else:
        Pl.answer(_say(rng, ["Done. {name}'s {f} is now {v} (was {old}).", "Updated {name} ({id}): {f} changed from {old} to {v}.",
                             "The {f} of {name} is set to {v}."], name=e["name"], f=f.phrase, v=fmt(v), old=fmt(r["previous"][f.name]), id=rid), keys=[v])
    return dict(id=rid, name=e["name"], known={f.name: v})


def t_set_noop(D, Pl, rng): return t_set(D, Pl, rng, noop=True)


def t_set_err(D, Pl, rng): return t_set(D, Pl, rng, err=True)


def t_cond(D, Pl, rng):
    fs = D.settable()
    if not fs: raise Skip("no settable")
    e = _pick_rec(D, rng); f2 = rng.choice(fs)
    f1 = rng.choice([f for f in D.FIELDS if f.kind in ("enum", "int", "num", "bool")] or [f2])
    cur = e[f1.name]
    if f1.kind in ("int", "num"):
        thr = cur + (rng.choice([-1, 1]) * max(1, abs(cur) // 4 or 1)) if f1.kind == "int" else round(cur * rng.choice([0.8, 1.2]), 2)
        cond_txt, holds = f"below {fmt(thr)}", cur < thr
    else:
        c = cur if rng.random() < 0.5 else f1.other(rng, cur)
        cond_txt, holds = f"{fmt(c)}", cur == c
    v = f2.other(rng, e[f2.name])
    Pl.user(_say(rng, ["If the {f1} of {name} is {c}, set its {f2} to {v}. Otherwise just tell me its {f1}.",
                       "Check {name}: when its {f1} is {c}, change the {f2} to {v}; if not, report the {f1}."],
                       f1=f1.phrase, name=e["name"], c=cond_txt, f2=f2.phrase, v=fmt(v)))
    hit, _ = _find(D, Pl, e["name"], rng, partial_ok=False)
    g = Pl.call(D, "get", **{D.idp: hit["id"]})[D.NOUN.replace(" ", "_")]
    if holds:
        Pl.par([D.set_call(hit["id"], f2.name, v)])
        Pl.answer(f"The {f1.phrase} of {e['name']} is {fmt(g[f1.name])}, so I set its {f2.phrase} to {fmt(v)}.", keys=[v])
    else:
        Pl.answer(f"The {f1.phrase} of {e['name']} is {fmt(g[f1.name])}, so I made no change.", keys=[g[f1.name]])
    return dict(id=hit["id"], name=e["name"], known=dict(g))


def t_copy(D, Pl, rng):
    fs = D.settable()
    if not fs or len(D.recs) < 2: raise Skip("copy")
    f = rng.choice(fs); a, b = rng.sample(sorted(D.recs.values(), key=lambda r: r["id"]), 2)
    if a[f.name] == b[f.name]: raise Skip("same")
    Pl.user(_say(rng, ["Make the {f} of {a} the same as {b}'s.", "Copy the {f} from {b} to {a}.", "{a} should have the same {f} as {b}. Fix it."],
                 f=f.phrase, a=a["name"], b=b["name"]))
    if rng.random() < 0.5:
        rs = Pl.par([(D, "search", {D.qp: b["name"]}), (D, "search", {D.qp: a["name"]})])
        hb = next(x for x in rs[0]["results"] if x["name"] == b["name"]); ha = next(x for x in rs[1]["results"] if x["name"] == a["name"])
    else:
        hb, _ = _find(D, Pl, b["name"], rng, partial_ok=False); ha = None
    val = hb[f.name] if f.name in hb else Pl.call(D, "get", **{D.idp: hb["id"]})[D.NOUN.replace(" ", "_")][f.name]
    if ha is None: ha, _ = _find(D, Pl, a["name"], rng, partial_ok=False)
    Pl.par([D.set_call(ha["id"], f.name, val)])
    Pl.answer(f"{a['name']} now has {f.phrase} {fmt(val)}, matching {b['name']}.", keys=[val])
    return dict(id=ha["id"], name=a["name"], known={f.name: val})


NEW_ADJ = ["North", "Blue", "Quiet", "Spare", "Second", "Backup", "Little", "Old", "New", "Main", "Side", "Upper", "Lower", "Rear", "Front"]


def _new_name(D, rng):
    for _ in range(50):
        base = rng.choice(D.NAMES); nm = rng.choice(NEW_ADJ) + " " + base
        if D.by_name(nm) is None: return nm
    raise Skip("name")


def t_create(D, Pl, rng):
    if not D.CAN_CREATE: raise Skip("create")
    nm = _new_name(D, rng)
    req = {f.name: f.rand(rng) for f in D.FIELDS if f.create}
    extra = [f for f in D.settable() if not f.create]
    then = rng.choice(extra) if extra and rng.random() < 0.6 else None
    tv = then.rand(rng) if then else None
    spec = ", ".join(f"{D.fld(k).phrase} {fmt(v)}" for k, v in req.items())
    if then:
        Pl.user(_say(rng, ["Add a new {noun} called {nm}{w}. Then set its {f} to {v} and give me its id.",
                           "Create the {noun} '{nm}'{w}, and after that change its {f} to {v}."],
                     noun=D.NOUN, nm=nm, w=(" with " + spec) if spec else "", f=then.phrase, v=fmt(tv)))
    else:
        Pl.user(_say(rng, ["Add a new {noun} called {nm}{w} and tell me its id.", "Please register a {noun} named {nm}{w}."],
                     noun=D.NOUN, nm=nm, w=(" with " + spec) if spec else ""))
    r = Pl.call(D, "create", name=nm, **req)
    rid = r["created"]["id"]
    if then:
        Pl.par([D.set_call(rid, then.name, tv)])
        Pl.answer(f"Created {nm} with id {rid} and set its {then.phrase} to {fmt(tv)}.", keys=[rid, tv])
    else:
        Pl.answer(f"Created {nm}; its id is {rid}.", keys=[rid])
    return dict(id=rid, name=nm, known=dict(r["created"]))


def t_create_exists(D, Pl, rng):
    if not D.CAN_CREATE or not D.settable(): raise Skip("create")
    e = _pick_rec(D, rng); f = rng.choice(D.settable()); v = f.other(rng, e[f.name])
    req = {x.name: x.rand(rng) for x in D.FIELDS if x.create}
    Pl.user(_say(rng, ["Add a {noun} named {nm} with {f} {v}. If it already exists, just update its {f}.",
                       "Make sure there is a {noun} called {nm} whose {f} is {v}."], noun=D.NOUN, nm=e["name"], f=f.phrase, v=fmt(v)))
    r = Pl.call(D, "create", name=e["name"], **req, **({f.name: v} if f.name not in req else {}))
    assert "error" in r and "id" in r, r
    Pl.par([D.set_call(r["id"], f.name, v)])
    Pl.answer(f"{e['name']} already existed (id {r['id']}), so I updated its {f.phrase} to {fmt(v)}.", keys=[v])
    return dict(id=r["id"], name=e["name"], known={f.name: v})


def t_bulk(D, Pl, rng):
    filt = [f for f in D.FIELDS if f.filt and f.kind == "enum"]; fs = D.settable()
    if not filt or not fs: raise Skip("bulk")
    g = rng.choice(filt); f = rng.choice([x for x in fs if x.name != g.name] or fs)
    groups = {}
    for r in D.recs.values(): groups.setdefault(r[g.name], []).append(r)
    ok = [k for k, v in groups.items() if 1 <= len(v) <= 4]
    if not ok: raise Skip("groups")
    w = rng.choice(sorted(ok)); v = f.rand(rng)
    Pl.user(_say(rng, ["Set the {f} to {v} for every {noun} whose {g} is {w}.", "All {nouns} with {g} {w} should have {f} {v}. Please update them."],
                 f=f.phrase, v=fmt(v), noun=D.NOUN, nouns=D.NOUNS, g=g.phrase, w=fmt(w)))
    r = Pl.call(D, "search", **{g.name: w})
    ids = [x["id"] for x in r["results"]]
    if rng.random() < 0.5: res = Pl.par([D.set_call(i, f.name, v) for i in ids])
    else: res = [Pl.par([D.set_call(i, f.name, v)])[0] for i in ids]
    nch = sum(1 for x in res if x.get("changed"))
    names = [x["name"] for x in r["results"]]
    Pl.answer(f"{len(ids)} {D.NOUNS if len(ids) != 1 else D.NOUN} with {g.phrase} {fmt(w)} ({', '.join(names)}): {nch} updated to {f.phrase} {fmt(v)}"
              + (f", {len(ids) - nch} already had it." if nch < len(ids) else "."), keys=names)
    return None


def t_delete(D, Pl, rng):
    if not D.CAN_DELETE: raise Skip("del")
    e = _pick_rec(D, rng)
    Pl.user(_say(rng, ["Delete the {noun} {name}.", "Remove {name} please.", "Get rid of the {noun} called {name}."], noun=D.NOUN, name=e["name"]))
    hit, _ = _find(D, Pl, e["name"], rng, partial_ok=False)
    Pl.call(D, "delete", **{D.idp: hit["id"]})
    Pl.answer(f"Deleted {e['name']} ({hit['id']}).", keys=[e["name"]])
    return None


def t_aggregate(D, Pl, rng):
    filt = [f for f in D.FIELDS if f.filt and f.kind == "enum"]; nums = [f for f in D.FIELDS if f.kind in ("int", "num")]
    if not filt: raise Skip("agg")
    g = rng.choice(filt)
    groups = {}
    for r in D.recs.values(): groups.setdefault(r[g.name], []).append(r)
    w = rng.choice(sorted(groups))
    if nums and rng.random() < 0.6 and len(groups[w]) <= 5:
        f = rng.choice(nums)
        Pl.user(_say(rng, ["What is the total {f} of all {nouns} with {g} {w}?", "Add up the {f} across the {nouns} whose {g} is {w}."],
                     f=f.phrase, nouns=D.NOUNS, g=g.phrase, w=fmt(w)))
        r = Pl.call(D, "search", **{g.name: w})
        if f.show: vals = [x[f.name] for x in r["results"]]
        else:
            gs = Pl.par([(D, "get", {D.idp: x["id"]}) for x in r["results"]]) if r["results"] else []
            vals = [x[D.NOUN.replace(" ", "_")][f.name] for x in gs]
        tot = round(sum(vals), 2) if f.kind == "num" else sum(vals)
        Pl.answer(f"{len(vals)} {D.NOUNS} have {g.phrase} {fmt(w)}; their total {f.phrase} is {fmt(tot)}{f.unit}.", keys=[tot])
    else:
        Pl.user(_say(rng, ["How many {nouns} have {g} {w}? List them.", "Which {nouns} are in {g} {w}?"], nouns=D.NOUNS, g=g.phrase, w=fmt(w)))
        r = Pl.call(D, "search", **{g.name: w})
        names = [x["name"] for x in r["results"]]
        Pl.answer(f"{len(names)}: " + ", ".join(names) + "." if names else f"None: no {D.NOUN} has {g.phrase} {fmt(w)}.", keys=names or [fmt(w)])
    return None


MISSING = ["Zephyr", "Orchid", "Granite", "Juniper", "Cobalt", "Marigold", "Tundra", "Saffron", "Quartz", "Willow"]


def t_missing(D, Pl, rng):
    nm = rng.choice(MISSING) + " " + rng.choice(D.NAMES).split()[-1]
    if any(_norm(nm) in _norm(r["name"]) for r in D.recs.values()): raise Skip("exists")
    f = rng.choice(D.FIELDS)
    Pl.user(_say(rng, ["What is the {f} of the {noun} {nm}?", "Look up {nm} and tell me its {f}."], f=f.phrase, noun=D.NOUN, nm=nm))
    r = Pl.call(D, "search", **{D.qp: nm})
    assert r["count"] == 0
    Pl.answer(f"I couldn't find any {D.NOUN} named {nm}; the search returned no results.", keys=[nm])
    return None


def t_ambiguous(D, Pl, rng):
    """partial name matching 2+ records -> clarifying question -> user picks -> act on the id from the EARLIER search result."""
    words = {}
    for r in D.recs.values():
        for w in set(r["name"].split()):
            if len(w) > 2: words.setdefault(w, []).append(r)
    amb = sorted(w for w, rs in words.items() if 2 <= len(rs) <= 3)
    fs = D.settable()
    if not amb or not fs: raise Skip("amb")
    w = rng.choice(amb); f = rng.choice(fs)
    cands = sorted(words[w], key=lambda r: r["name"]); tgt = rng.choice(cands); v = f.other(rng, tgt[f.name])
    Pl.user(_say(rng, ["Change the {f} of the {w} {noun} to {v}.", "Set {w}'s {f} to {v}."], f=f.phrase, w=w, noun=D.NOUN, v=fmt(v)))
    r = Pl.call(D, "search", **{D.qp: w})
    hits = [x for x in r["results"]]
    if len(hits) < 2: raise Skip("amb2")
    Pl.ask(f"I found {len(hits)} {D.NOUNS} matching '{w}': " + ", ".join(f"{x['name']} ({x['id']})" for x in hits) + ". Which one do you mean?")
    Pl.user(_say(rng, ["The {n} one.", "I meant {n}.", "{n}, please."], n=tgt["name"]), kind="goal")
    rid = next(x["id"] for x in hits if x["name"] == tgt["name"])
    Pl.par([D.set_call(rid, f.name, v)])
    Pl.answer(f"Updated {tgt['name']} ({rid}): {f.phrase} is now {fmt(v)}.", keys=[v])
    return dict(id=rid, name=tgt["name"], known={f.name: v})


GENERIC = [(t_lookup, 3), (t_set, 3), (t_set_noop, 1.5), (t_set_err, 0.7), (t_cond, 1.5), (t_copy, 1.2), (t_create, 1.2), (t_create_exists, 0.8),
           (t_bulk, 1.2), (t_delete, 0.6), (t_aggregate, 1.2), (t_missing, 0.3), (t_ambiguous, 0.8)]


# ====================================================================== follow-up templates (state + focus carried from the previous user turn)
def f_set_it(D, Pl, rng, focus):
    fs = [f for f in D.settable() if f.name not in focus["known"]] or D.settable()
    if not fs or focus["id"] not in D.recs: raise Skip("f")
    f = rng.choice(fs); v = f.other(rng, D.recs[focus["id"]][f.name])
    Pl.user(_say(rng, ["Now also set its {f} to {v}.", "Great. Change its {f} to {v} too.", "And make the {f} {v}."], f=f.phrase, v=fmt(v)))
    Pl.par([D.set_call(focus["id"], f.name, v)])
    Pl.answer(f"Done: {focus['name']} now has {f.phrase} {fmt(v)}.", keys=[v])
    focus["known"][f.name] = v
    return focus


def f_known(D, Pl, rng, focus):
    ks = [k for k in focus["known"] if k not in ("id", "name") and any(f.name == k for f in D.FIELDS)]
    if not ks: raise Skip("f")
    k = rng.choice(ks); f = D.fld(k)
    Pl.user(_say(rng, ["Sorry, what was its {f} again?", "Remind me, what's the {f} of {name}?"], f=f.phrase, name=focus["name"]))
    Pl.answer(f"The {f.phrase} of {focus['name']} is {fmt(focus['known'][k])}{f.unit}.", keys=[focus["known"][k]])
    return focus


def f_get_it(D, Pl, rng, focus):
    fs = [f for f in D.FIELDS if f.name not in focus["known"]]
    if not fs or focus["id"] not in D.recs: raise Skip("f")
    f = rng.choice(fs)
    Pl.user(_say(rng, ["And what's its {f}?", "What {f} does it have?", "Also tell me the {f} of {name}."], f=f.phrase, name=focus["name"]))
    g = Pl.call(D, "get", **{D.idp: focus["id"]})[D.NOUN.replace(" ", "_")]
    Pl.answer(f"{focus['name']} has {f.phrase} {fmt(g[f.name])}{f.unit}.", keys=[g[f.name]])
    focus["known"].update(g)
    return focus


def f_delete_it(D, Pl, rng, focus):
    if not D.CAN_DELETE or focus["id"] not in D.recs: raise Skip("f")
    Pl.user(_say(rng, ["Actually, delete it.", "On second thought, remove {name}."], name=focus["name"]))
    Pl.call(D, "delete", **{D.idp: focus["id"]})
    Pl.answer(f"Deleted {focus['name']} ({focus['id']}).", keys=[focus["name"]])
    return None


FOLLOW = [(f_set_it, 3), (f_known, 1.5), (f_get_it, 2), (f_delete_it, 0.6)]
