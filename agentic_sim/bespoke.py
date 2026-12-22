"""Hand-written domains with their own semantics: shell-lite (one command-string tool over a virtual FS, absolute paths only, no cwd),
spreadsheet cells, key-value store, bank ledger (transfers between accounts), calendar (conflicts + free slots)."""
import re, shlex
from .core import Domain, Tool, ToolError, P
from .entity import Skip, _say
from .planner import fmt


# ====================================================================== shell-lite
WORDS = ["alpha", "budget", "draft", "notes", "report", "backup", "summary", "invoice", "todo", "readme", "config", "results", "plan", "log"]


class Shell(Domain):
    NAME = "shell"

    def build(self, rng):
        fs = {"/": "dir"}
        tops = rng.sample(["/home", "/srv", "/data", "/projects", "/docs", "/var"], 3)
        for t in tops:
            fs[t] = "dir"
            for s in rng.sample(["2025", "2026", "drafts", "shared", "old", "team", "misc"], rng.randint(1, 3)):
                fs[f"{t}/{s}"] = "dir"
        dirs = sorted(p for p, v in fs.items() if v == "dir" and p != "/")
        for _ in range(rng.randint(6, 11)):
            d = rng.choice(dirs); nm = rng.choice(WORDS) + rng.choice(["", "_v2", "_final", "_old", str(rng.randint(1, 9))]) + rng.choice([".txt", ".md", ".csv", ".log"])
            p = f"{d}/{nm}"
            if p in fs: continue
            lines = [f"{rng.choice(WORDS)} {rng.choice(['ok', 'pending', 'error', 'done', 'todo'])} {rng.randint(1, 999)}" for _ in range(rng.randint(2, 8))]
            fs[p] = "\n".join(lines)
        self.state = dict(fs=fs)

    def canon(self): return dict(fs=sorted(self.state["fs"].items()))

    def make_tools(self, vr):
        return [Tool("run", self.pick(["run", "shell", "exec_command", "sh"]),
                     "Run one command on the virtual file system. Paths must be absolute. Commands: ls DIR | cat FILE | mkdir DIR | write FILE TEXT | "
                     "append FILE TEXT | mv SRC DST | rm PATH | wc FILE | grep PATTERN FILE | find NAME",
                     [P("command", "string", "the command line, e.g. ls /docs")], self._run, True)]

    @property
    def fs(self): return self.state["fs"]

    def _abs(self, p):
        if not p.startswith("/"): raise ToolError(f"path must be absolute: {p}")
        return p.rstrip("/") or "/"

    def _parent(self, p): return p.rsplit("/", 1)[0] or "/"

    def _run(self, command):
        try: a = shlex.split(command)
        except ValueError: raise ToolError("could not parse command")
        if not a: raise ToolError("empty command")
        c, args = a[0], a[1:]
        fs = self.fs
        if c == "ls":
            d = self._abs(args[0] if args else "/")
            if fs.get(d) != "dir": raise ToolError(f"ls: {d}: no such directory")
            pre = d.rstrip("/") + "/"
            kids = sorted(p[len(pre):] + ("/" if fs[p] == "dir" else "") for p in fs if p.startswith(pre) and p != d and "/" not in p[len(pre):])
            return {"dir": d, "entries": kids}
        if c in ("cat", "wc"):
            if len(args) != 1: raise ToolError(f"usage: {c} FILE")
            p = self._abs(args[0])
            if p not in fs: raise ToolError(f"{c}: {p}: no such file")
            if fs[p] == "dir": raise ToolError(f"{c}: {p}: is a directory")
            if c == "cat": return {"file": p, "content": fs[p]}
            return {"file": p, "lines": len(fs[p].split("\n")), "words": len(fs[p].split())}
        if c in ("mkdir", "rm") and not args: raise ToolError("usage: mkdir DIR" if c == "mkdir" else "usage: rm PATH")
        if c == "mkdir":
            p = self._abs(args[0])
            if p in fs: return {"ok": True, "changed": False, "message": f"mkdir: {p} already exists"}
            if fs.get(self._parent(p)) != "dir": raise ToolError(f"mkdir: parent of {p} does not exist")
            fs[p] = "dir"; return {"ok": True, "changed": True, "created": p}
        if c in ("write", "append"):
            if len(args) < 2: raise ToolError(f"usage: {c} FILE TEXT")
            p = self._abs(args[0]); txt = " ".join(args[1:])
            if fs.get(self._parent(p)) != "dir": raise ToolError(f"{c}: directory {self._parent(p)} does not exist")
            if fs.get(p) == "dir": raise ToolError(f"{c}: {p} is a directory")
            if c == "write" or p not in fs: fs[p] = txt
            else: fs[p] = fs[p] + "\n" + txt
            return {"ok": True, "file": p, "lines": len(fs[p].split("\n"))}
        if c == "mv":
            if len(args) != 2: raise ToolError("usage: mv SRC DST")
            s, d = self._abs(args[0]), self._abs(args[1])
            if s not in fs: raise ToolError(f"mv: {s}: no such file or directory")
            if fs.get(d) == "dir": d = d.rstrip("/") + "/" + s.rsplit("/", 1)[1]
            if fs.get(self._parent(d)) != "dir": raise ToolError(f"mv: directory {self._parent(d)} does not exist")
            if d in fs: raise ToolError(f"mv: {d} already exists")
            for k in sorted([k for k in fs if k == s or k.startswith(s + "/")]): fs[d + k[len(s):]] = fs.pop(k)
            return {"ok": True, "moved": s, "to": d}
        if c == "rm":
            p = self._abs(args[0])
            if p not in fs: raise ToolError(f"rm: {p}: no such file or directory")
            if p == "/": raise ToolError("rm: refusing to remove /")
            for k in [k for k in fs if k == p or k.startswith(p + "/")]: del fs[k]
            return {"ok": True, "removed": p}
        if c == "grep":
            if len(args) != 2: raise ToolError("usage: grep PATTERN FILE")
            p = self._abs(args[1])
            if p not in fs or fs[p] == "dir": raise ToolError(f"grep: {p}: no such file")
            return {"file": p, "matches": [dict(line=i + 1, text=l) for i, l in enumerate(fs[p].split("\n")) if args[0] in l]}
        if c == "find":
            if len(args) != 1: raise ToolError("usage: find NAME")
            return {"paths": sorted(p for p in fs if args[0] in p.rsplit("/", 1)[-1] and p != "/")}
        raise ToolError(f"unknown command '{c}'")

    def files(self): return sorted(p for p, v in self.fs.items() if v != "dir")

    def tasks(self): return [(sh_read_line, 2), (sh_count, 1.5), (sh_archive, 2.5), (sh_grep, 2), (sh_note, 1.5)]


def _sh(D, Pl, cmd): return Pl.call(D, "run", command=cmd)


def _uniq_name(D, rng):
    fs = D.files(); names = {}
    for p in fs: names.setdefault(p.rsplit("/", 1)[1], []).append(p)
    u = sorted(n for n, ps in names.items() if len(ps) == 1)
    if not u: raise Skip("names")
    return rng.choice(u)


def sh_read_line(D, Pl, rng):
    nm = _uniq_name(D, rng); k = rng.randint(1, 2)
    Pl.user(_say(rng, ["Somewhere there's a file called {n}. What does line {k} of it say?", "Find {n} and tell me its line {k}."], n=nm, k=k))
    r = _sh(D, Pl, f"find {nm}")
    path = next(p for p in r["paths"] if p.endswith("/" + nm))
    c = _sh(D, Pl, f"cat {path}")
    ln = c["content"].split("\n")
    if k > len(ln): Pl.answer(f"{path} has only {len(ln)} line(s).", keys=[path]); return None
    Pl.answer(f"Line {k} of {path} is: {ln[k - 1]}", keys=[ln[k - 1]])
    return None


def sh_count(D, Pl, rng):
    nm = _uniq_name(D, rng)
    Pl.user(_say(rng, ["How many lines are in {n}?", "Count the lines and words of the file {n}."], n=nm))
    r = _sh(D, Pl, f"find {nm}")
    path = next(p for p in r["paths"] if p.endswith("/" + nm))
    w = _sh(D, Pl, f"wc {path}")
    Pl.answer(f"{path} has {w['lines']} lines and {w['words']} words.", keys=[w["lines"]])
    return None


def sh_archive(D, Pl, rng):
    nm = _uniq_name(D, rng)
    tops = sorted(p for p, v in D.fs.items() if v == "dir" and p.count("/") == 1)
    dst = rng.choice(tops) + "/" + rng.choice(["archive", "old", "done", "keep"])
    Pl.user(_say(rng, ["Move {n} into {d}. Create that folder first if it doesn't exist.", "Archive the file {n} under {d} (make the directory if needed)."], n=nm, d=dst))
    r = _sh(D, Pl, f"find {nm}")
    path = next(p for p in r["paths"] if p.endswith("/" + nm))
    if rng.random() < 0.3 and dst not in D.fs:
        m = _sh(D, Pl, f"mv {path} {dst}/{nm}")
        assert "error" in m
    _sh(D, Pl, f"mkdir {dst}")
    m = _sh(D, Pl, f"mv {path} {dst}")
    if "error" in m: Pl.answer(f"Could not move it: {m['error']}.", keys=[]); return None
    if rng.random() < 0.5:
        l = _sh(D, Pl, f"ls {dst}")
        Pl.answer(f"Moved {path} to {m['to']}. {dst} now contains: {', '.join(l['entries'])}.", keys=[m["to"]])
    else:
        Pl.answer(f"Moved {path} to {m['to']}.", keys=[m["to"]])
    return None


def sh_grep(D, Pl, rng):
    fs = D.files(); p = rng.choice(fs); word = rng.choice(["error", "pending", "done", "todo", "ok"])
    d = D._parent(p)
    Pl.user(_say(rng, ["Which lines of {p} contain '{w}'? Give me the line numbers.", "In {d}, the file {n}: find the lines mentioning {w}."],
                 p=p, w=word, d=d, n=p.rsplit("/", 1)[1]))
    if rng.random() < 0.3:
        e = _sh(D, Pl, f"grep {word} {p.rsplit('/', 1)[1]}")
        assert "error" in e
    g = _sh(D, Pl, f"grep {word} {p}")
    ls = [m["line"] for m in g["matches"]]
    Pl.answer(f"Lines {', '.join(map(str, ls))} of {p} contain '{word}'." if ls else f"No line of {p} contains '{word}'.", keys=ls or [p])
    return None


def sh_note(D, Pl, rng):
    dirs = sorted(p for p, v in D.fs.items() if v == "dir" and p != "/")
    d = rng.choice(dirs); nm = rng.choice(["NOTES.txt", "todo.txt", "changes.md", "status.md"]); txt = rng.choice(["check backups", "ship v2", "call vendor", "rotate keys"])
    p = f"{d}/{nm}"
    Pl.user(f"Add the line '{txt}' to {p} (create the file if it isn't there), then show me the file.")
    _sh(D, Pl, f"append {p} '{txt}'")
    c = _sh(D, Pl, f"cat {p}")
    Pl.answer(f"{p} now reads:\n{c['content']}", keys=[txt])
    return None


# ====================================================================== spreadsheet
LABELS = ["Rent", "Power", "Water", "Internet", "Groceries", "Transport", "Insurance", "Phone", "Gym", "Books", "Repairs", "Travel"]
COLS = "ABCDEF"


class Sheets(Domain):
    NAME = "sheets"

    def build(self, rng):
        self.state = dict(sheets={})
        for nm in rng.sample(["Budget 2027", "Q1 Costs", "Household", "Club Dues", "Trip Fund"], rng.randint(2, 3)):
            sid = self.new_id("sh"); cells = {"A1": "Item", "B1": "Jan", "C1": "Feb", "D1": "Mar"}
            for i, lab in enumerate(rng.sample(LABELS, rng.randint(4, 7))):
                cells[f"A{i + 2}"] = lab
                for c in "BCD": cells[f"{c}{i + 2}"] = rng.randint(10, 900)
            self.state["sheets"][sid] = dict(name=nm, cells=cells)

    def canon(self): return {s["name"]: sorted(s["cells"].items(), key=str) for s in self.state["sheets"].values()}

    def make_tools(self, vr):
        sp = self.pick(["sheet_id", "id"])
        self.sp = sp
        return [Tool("list", self.pick(["list_sheets", "get_sheets", "sheets_index"]), "List spreadsheets with their ids and names.", [], self._list, False),
                Tool("read", self.pick(["read_range", "get_cells", "range_values"]), "Read cell values in a rectangular range like B2:D5 (or one cell like C3).",
                     [P(sp, "string", "spreadsheet id"), P("range", "string", "A1-style range")], self._read, False),
                Tool("write", self.pick(["write_cell", "set_cell", "update_cell"]), "Write a value (number or text) into one cell.",
                     [P(sp, "string", "spreadsheet id"), P("cell", "string", "cell reference, e.g. E4"), P("value", "string", "value; numbers are stored as numbers")], self._write, True),
                Tool("find", self.pick(["find_cells", "search_cells", "locate_value"]), "Find the cells whose value equals the given text (case-insensitive).",
                     [P(sp, "string", "spreadsheet id"), P("value", "string", "text to look for")], self._find, False)]

    def _sheet(self, sid):
        s = self.state["sheets"].get(sid)
        if s is None: raise ToolError(f"no spreadsheet with id {sid}")
        return s

    def _list(self): return {"sheets": [dict(id=k, name=v["name"]) for k, v in sorted(self.state["sheets"].items())]}

    @staticmethod
    def _rc(ref):
        m = re.fullmatch(r"([A-Fa-f])([1-9][0-9]?)", ref.strip())
        if not m: raise ToolError(f"bad cell reference '{ref}' (columns A-F, rows 1-99)")
        return m.group(1).upper(), int(m.group(2))

    def _read(self, **a):
        s = self._sheet(a[self.sp]); rg = a["range"].split(":")
        if len(rg) == 1: rg = rg * 2
        if len(rg) != 2: raise ToolError("range must look like B2:D5")
        (c0, r0), (c1, r1) = self._rc(rg[0]), self._rc(rg[1])
        out = {}
        for r in range(r0, r1 + 1):
            for c in COLS[COLS.index(c0):COLS.index(c1) + 1]:
                out[f"{c}{r}"] = s["cells"].get(f"{c}{r}")
        return {"values": out}

    def _write(self, **a):
        s = self._sheet(a[self.sp]); c, r = self._rc(a["cell"]); v = a["value"]
        if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()): v = int(v)
        elif isinstance(v, str) and re.fullmatch(r"-?\d+\.\d+", v.strip()): v = float(v)
        k = f"{c}{r}"
        if s["cells"].get(k) == v: return {"ok": True, "changed": False, "message": f"{k} already holds {fmt(v)}"}
        old = s["cells"].get(k); s["cells"][k] = v
        return {"ok": True, "changed": True, "cell": k, "value": v, "previous": old}

    def _find(self, **a):
        s = self._sheet(a[self.sp]); q = str(a["value"]).strip().lower()
        return {"cells": sorted((k for k, v in s["cells"].items() if str(v).strip().lower() == q), key=lambda k: (int(k[1:]), k[0]))}

    def tasks(self): return [(ss_lookup, 2.5), (ss_total, 2), (ss_update, 2), (ss_compare, 1.2)]


def _sheet_pick(D, rng):
    sid = rng.choice(sorted(D.state["sheets"])); s = D.state["sheets"][sid]
    labs = [(k, v) for k, v in s["cells"].items() if k[0] == "A" and k != "A1"]
    return sid, s, labs


def _open_sheet(D, Pl, name):
    r = Pl.call(D, "list")
    return next(x["id"] for x in r["sheets"] if x["name"] == name)


def ss_lookup(D, Pl, rng):
    sid, s, labs = _sheet_pick(D, rng); cell, lab = rng.choice(labs); col, mon = rng.choice([("B", "Jan"), ("C", "Feb"), ("D", "Mar")])
    Pl.user(_say(rng, ["In the spreadsheet {s}, what is the {m} value for {l}?", "Check {s}: how much was {l} in {m}?"], s=s["name"], m=mon, l=lab))
    sid2 = _open_sheet(D, Pl, s["name"])
    f = Pl.call(D, "find", **{D.sp: sid2, "value": lab})
    row = f["cells"][0][1:]
    v = Pl.call(D, "read", **{D.sp: sid2, "range": f"{col}{row}"})["values"][f"{col}{row}"]
    Pl.answer(f"{lab} in {mon} is {fmt(v)} (cell {col}{row} of {s['name']}).", keys=[v])
    return None


def ss_total(D, Pl, rng):
    sid, s, labs = _sheet_pick(D, rng); col, mon = rng.choice([("B", "Jan"), ("C", "Feb"), ("D", "Mar")])
    rows = sorted(int(k[1:]) for k, _ in labs); last = max(rows)
    Pl.user(f"In {s['name']}, add up the {mon} column for all items and write the total in the row right below the last item, with 'Total' in column A.")
    sid2 = _open_sheet(D, Pl, s["name"])
    r = Pl.call(D, "read", **{D.sp: sid2, "range": f"A2:{col}{last + 1}"})["values"]
    nums = [v for k, v in r.items() if k[0] == col and isinstance(v, (int, float))]
    lastrow = max(int(k[1:]) for k, v in r.items() if k[0] == "A" and v is not None)
    tot = sum(nums)
    Pl.par([(D, "write", {D.sp: sid2, "cell": f"A{lastrow + 1}", "value": "Total"}), (D, "write", {D.sp: sid2, "cell": f"{col}{lastrow + 1}", "value": str(tot)})])
    Pl.answer(f"The {mon} total is {tot}; written to {col}{lastrow + 1} with the label in A{lastrow + 1}.", keys=[tot])
    return None


def ss_update(D, Pl, rng):
    sid, s, labs = _sheet_pick(D, rng); cell, lab = rng.choice(labs); col, mon = rng.choice([("B", "Jan"), ("C", "Feb"), ("D", "Mar")])
    cur = s["cells"][f"{col}{cell[1:]}"]; v = cur if rng.random() < 0.25 else rng.randint(10, 900)
    Pl.user(f"Set {lab}'s {mon} amount to {v} in {s['name']}.")
    sid2 = _open_sheet(D, Pl, s["name"])
    f = Pl.call(D, "find", **{D.sp: sid2, "value": lab}); row = f["cells"][0][1:]
    w = Pl.call(D, "write", **{D.sp: sid2, "cell": f"{col}{row}", "value": str(v)})
    if w.get("changed") is False: Pl.answer(f"{lab} for {mon} was already {v}; nothing changed.", keys=[v])
    else: Pl.answer(f"Updated {col}{row}: {lab} {mon} is now {v} (was {fmt(w['previous'])}).", keys=[v])
    return None


def ss_compare(D, Pl, rng):
    sid, s, labs = _sheet_pick(D, rng)
    if len(labs) < 2: raise Skip("cmp")
    (c1, l1), (c2, l2) = rng.sample(labs, 2)
    Pl.user(f"In {s['name']}, which was higher in Mar: {l1} or {l2}? By how much?")
    sid2 = _open_sheet(D, Pl, s["name"])
    fs = Pl.par([(D, "find", {D.sp: sid2, "value": l1}), (D, "find", {D.sp: sid2, "value": l2})])
    r1, r2 = fs[0]["cells"][0][1:], fs[1]["cells"][0][1:]
    vs = Pl.par([(D, "read", {D.sp: sid2, "range": f"D{r1}"}), (D, "read", {D.sp: sid2, "range": f"D{r2}"})])
    v1, v2 = vs[0]["values"][f"D{r1}"], vs[1]["values"][f"D{r2}"]
    if v1 == v2: Pl.answer(f"They were equal in Mar: {v1} each.", keys=[v1]); return None
    hi, lo = ((l1, v1), (l2, v2)) if v1 > v2 else ((l2, v2), (l1, v1))
    Pl.answer(f"{hi[0]} was higher in Mar: {hi[1]} vs {lo[1]} for {lo[0]}, a difference of {hi[1] - lo[1]}.", keys=[hi[0], abs(v1 - v2)])
    return None


# ====================================================================== key-value store
class KV(Domain):
    NAME = "kvstore"

    def build(self, rng):
        kv = {}
        for svc in rng.sample(["api", "web", "worker", "cache", "auth", "billing"], 3):
            for k in rng.sample(["timeout_s", "replicas", "log_level", "max_conn", "region", "feature_beta"], rng.randint(2, 4)):
                kv[f"{svc}/{k}"] = {"timeout_s": rng.choice([5, 10, 30, 60]), "replicas": rng.randint(1, 6), "log_level": rng.choice(["debug", "info", "warn"]),
                                    "max_conn": rng.choice([50, 100, 200]), "region": rng.choice(["eu-1", "us-2", "ap-3"]), "feature_beta": rng.choice(["on", "off"])}[k]
        kv["counters/deploys"] = rng.randint(3, 80)
        self.state = dict(kv=kv)

    def canon(self): return dict(kv=sorted(self.state["kv"].items(), key=str))

    def make_tools(self, vr):
        return [Tool("get", self.pick(["kv_get", "get_key", "read_key"]), "Read the value of a key.", [P("key", "string", "full key, e.g. api/timeout_s")], self._get, False),
                Tool("put", self.pick(["kv_put", "set_key", "write_key"]), "Store a value under a key (creates or overwrites). Returns the previous value.",
                     [P("key", "string", "full key"), P("value", "string", "value; integers are stored as integers")], self._put, True),
                Tool("del", self.pick(["kv_delete", "delete_key", "remove_key"]), "Delete a key.", [P("key", "string", "full key")], self._del, True),
                Tool("keys", self.pick(["kv_list", "list_keys", "scan_keys"]), "List keys that start with a prefix.",
                     [P("prefix", "string", "key prefix, e.g. api/", required=False)], self._keys, False),
                Tool("incr", self.pick(["kv_incr", "increment_key", "bump_counter"]), "Add an integer to an integer value.",
                     [P("key", "string", "full key"), P("by", "integer", "amount to add", required=False, default=1)], self._incr, True)]

    @property
    def kv(self): return self.state["kv"]

    def _get(self, key):
        if key not in self.kv: raise ToolError(f"key not found: {key}")
        return {"key": key, "value": self.kv[key]}

    def _put(self, key, value):
        v = int(value) if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()) else value
        old = self.kv.get(key)
        if old == v: return {"ok": True, "changed": False, "message": f"{key} already equals {fmt(v)}"}
        self.kv[key] = v; return {"ok": True, "changed": True, "key": key, "previous": old}

    def _del(self, key):
        if key not in self.kv: raise ToolError(f"key not found: {key}")
        v = self.kv.pop(key); return {"ok": True, "deleted": key, "value": v}

    def _keys(self, prefix=""): return {"keys": sorted(k for k in self.kv if k.startswith(prefix or ""))}

    def _incr(self, key, by=1):
        if key not in self.kv: raise ToolError(f"key not found: {key}")
        if not isinstance(self.kv[key], int): raise ToolError(f"value of {key} is not an integer")
        self.kv[key] += by; return {"key": key, "value": self.kv[key]}

    def tasks(self): return [(kv_rename, 2), (kv_copy, 2), (kv_dump, 2), (kv_bump, 1.5), (kv_default, 1.5)]


def kv_rename(D, Pl, rng):
    k = rng.choice(sorted(D.kv)); svc, name = k.split("/"); nk = f"{svc}/{rng.choice(['old_', 'legacy_', 'v1_'])}{name}"
    Pl.user(f"Rename the key {k} to {nk}, keeping its value.")
    g = Pl.call(D, "get", key=k)
    Pl.call(D, "put", key=nk, value=str(g["value"]))
    Pl.call(D, "del", key=k)
    Pl.answer(f"Renamed {k} to {nk} (value {fmt(g['value'])}).", keys=[nk])
    return None


def kv_copy(D, Pl, rng):
    svcs = sorted({k.split("/")[0] for k in D.kv if "/" in k and not k.startswith("counters")})
    if len(svcs) < 2: raise Skip("kv")
    a, b = rng.sample(svcs, 2)
    keys = sorted(k for k in D.kv if k.startswith(a + "/"))
    if len(keys) > 3: keys = keys[:3]
    names = [k.split("/")[1] for k in keys]
    Pl.user(f"Copy the {', '.join(names)} settings of {a} over to {b}.")
    gs = Pl.par([(D, "get", {"key": k}) for k in keys])
    ws = Pl.par([(D, "put", {"key": f"{b}/{n}", "value": str(g['value'])}) for n, g in zip(names, gs)])
    same = [n for n, w in zip(names, ws) if w.get("changed") is False]
    Pl.answer(f"Copied {len(names)} keys from {a} to {b}: " + ", ".join(f"{b}/{n} = {fmt(g['value'])}" for n, g in zip(names, gs))
              + (f" ({', '.join(same)} already matched)." if same else "."), keys=[fmt(g["value"]) for g in gs])
    return None


def kv_dump(D, Pl, rng):
    svc = rng.choice(sorted({k.split("/")[0] for k in D.kv}))
    Pl.user(f"Show me every setting stored for {svc}.")
    ks = Pl.call(D, "keys", prefix=svc + "/")["keys"]
    gs = Pl.par([(D, "get", {"key": k}) for k in ks])
    Pl.answer("; ".join(f"{g['key']} = {fmt(g['value'])}" for g in gs) + ".", keys=[fmt(g["value"]) for g in gs])
    return None


def kv_bump(D, Pl, rng):
    by = rng.randint(1, 5)
    Pl.user(f"We just shipped {by} deploys. Bump the deploy counter and tell me the new count.")
    if rng.random() < 0.4:
        ks = Pl.call(D, "keys", prefix="counters")["keys"]; key = next(k for k in ks if "deploy" in k)
    else: key = "counters/deploys"
    r = Pl.call(D, "incr", key=key, by=by)
    Pl.answer(f"The deploy counter is now {r['value']}.", keys=[r["value"]])
    return None


def kv_default(D, Pl, rng):
    svc = rng.choice(sorted({k.split("/")[0] for k in D.kv if not k.startswith("counters")})); name = rng.choice(["timeout_s", "replicas", "log_level", "max_conn"])
    k = f"{svc}/{name}"; dv = {"timeout_s": 30, "replicas": 2, "log_level": "info", "max_conn": 100}[name]
    Pl.user(f"Make sure {k} is set. If it's missing, set it to {dv}; if it exists, leave it and tell me the value.")
    g = Pl.call(D, "get", key=k)
    if "error" in g:
        Pl.call(D, "put", key=k, value=str(dv)); Pl.answer(f"{k} was missing; set it to {dv}.", keys=[dv])
    else:
        Pl.answer(f"{k} already exists with value {fmt(g['value'])}; left unchanged.", keys=[fmt(g["value"])])
    return None


# ====================================================================== bank ledger
class Ledger(Domain):
    NAME = "ledger"

    def build(self, rng):
        self.state = dict(acc={}, tx={})
        for nm in rng.sample(["Everyday", "Savings", "Holiday Pot", "Bills", "Emergency", "Business"], rng.randint(3, 5)):
            self.state["acc"][self.new_id("acct")] = dict(name=nm, balance=round(rng.uniform(20, 3000), 2))
        for _ in range(rng.randint(5, 10)):
            a = rng.choice(sorted(self.state["acc"]))
            self.state["tx"][self.new_id("tx")] = dict(account=a, amount=round(-rng.uniform(3, 400), 2), payee=rng.choice(["GroceryCo", "CityPower", "RailPass", "Cafe Lune", "BookNook", "GymOne"]), tag="")
        self.initial_tx = set(self.state["tx"])

    def canon(self):
        return dict(acc=sorted((v["name"], round(v["balance"], 2)) for v in self.state["acc"].values()),
                    tx=sorted((k if k in self.initial_tx else "new", self.state["acc"][v["account"]]["name"], v["amount"], v["payee"], v["tag"]) for k, v in self.state["tx"].items()))

    def make_tools(self, vr):
        ap = self.pick(["account_id", "acct"]); self.ap = ap
        return [Tool("accounts", self.pick(["list_accounts", "get_accounts", "accounts_overview"]), "List accounts (id and name).", [], self._accounts, False),
                Tool("balance", self.pick(["get_balance", "account_balance", "check_balance"]), "Current balance of an account.",
                     [P(ap, "string", "account id")], self._balance, False),
                Tool("transfer", self.pick(["transfer_funds", "move_money", "make_transfer"]), "Move money between two accounts. Fails if the source balance is too low.",
                     [P("from_" + ap, "string", "source account id"), P("to_" + ap, "string", "destination account id"), P("amount", "number", "amount, > 0")], self._transfer, True),
                Tool("history", self.pick(["list_transactions", "recent_transactions", "account_history"]), "Transactions of an account, newest first.",
                     [P(ap, "string", "account id"), P("limit", "integer", "max rows", required=False, default=10)], self._history, False),
                Tool("tag", self.pick(["tag_transaction", "label_transaction", "categorize_transaction"]), "Set the tag of a transaction.",
                     [P("transaction_id", "string", "transaction id"), P("tag", "string", "tag", enum=["food", "utilities", "transport", "leisure", "health", "other"])], self._tag, True)]

    def _acc(self, i):
        a = self.state["acc"].get(i)
        if a is None: raise ToolError(f"no account with id {i}")
        return a

    def _accounts(self): return {"accounts": [dict(id=k, name=v["name"]) for k, v in sorted(self.state["acc"].items())]}

    def _balance(self, **a): x = self._acc(a[self.ap]); return {"id": a[self.ap], "name": x["name"], "balance": round(x["balance"], 2)}

    def _transfer(self, **a):
        f, t, amt = self._acc(a["from_" + self.ap]), self._acc(a["to_" + self.ap]), round(float(a["amount"]), 2)
        if a["from_" + self.ap] == a["to_" + self.ap]: raise ToolError("source and destination are the same account")
        if amt <= 0: raise ToolError("amount must be positive")
        if f["balance"] + 1e-9 < amt: raise ToolError(f"insufficient funds: {f['name']} has {f['balance']:.2f}", available=round(f["balance"], 2))
        f["balance"] = round(f["balance"] - amt, 2); t["balance"] = round(t["balance"] + amt, 2)
        tid = self.new_id("tx"); self.state["tx"][tid] = dict(account=a["from_" + self.ap], amount=-amt, payee="transfer:" + t["name"], tag="other")
        return {"ok": True, "transaction_id": tid, "from_balance": f["balance"], "to_balance": t["balance"]}

    def _history(self, **a):
        self._acc(a[self.ap]); lim = a.get("limit") or 10
        rows = [dict(id=k, amount=v["amount"], payee=v["payee"], tag=v["tag"]) for k, v in sorted(self.state["tx"].items()) if v["account"] == a[self.ap]]
        return {"transactions": rows[:lim]}

    def _tag(self, **a):
        t = self.state["tx"].get(a["transaction_id"])
        if t is None: raise ToolError(f"no transaction {a['transaction_id']}")
        if t["tag"] == a["tag"]: return {"ok": True, "changed": False, "message": f"already tagged {a['tag']}"}
        t["tag"] = a["tag"]; return {"ok": True, "changed": True, "transaction_id": a["transaction_id"], "tag": a["tag"]}

    def tasks(self): return [(lg_transfer, 3), (lg_balance, 1.5), (lg_tag_biggest, 2), (lg_sweep, 1.5)]


def _acc_ids(D, Pl):
    r = Pl.call(D, "accounts"); return {x["name"]: x["id"] for x in r["accounts"]}


def lg_transfer(D, Pl, rng):
    names = sorted(v["name"] for v in D.state["acc"].values()); a, b = rng.sample(names, 2)
    bal = next(v["balance"] for v in D.state["acc"].values() if v["name"] == a)
    amt = round(bal + rng.randint(10, 200), 2) if rng.random() < 0.3 else round(rng.uniform(5, max(6, bal * 0.8)), 2)
    if amt > bal and bal < 1: raise Skip("poor")
    Pl.user(_say(rng, ["Move {m} from {a} to {b}. If there isn't enough, move everything that's in {a}.",
                       "Transfer {m} from my {a} account into {b} (or the full balance if it's short)."], m=f"{amt:.2f}", a=a, b=b))
    ids = _acc_ids(D, Pl)
    r = Pl.call(D, "transfer", **{"from_" + D.ap: ids[a], "to_" + D.ap: ids[b], "amount": amt})
    if "error" in r:
        r = Pl.call(D, "transfer", **{"from_" + D.ap: ids[a], "to_" + D.ap: ids[b], "amount": r["available"]})
        Pl.answer(f"{a} only had enough for a partial transfer, so I moved its full balance. {a}: {fmt(r['from_balance'])}, {b}: {fmt(r['to_balance'])}.", keys=[fmt(r["to_balance"])])
    else:
        Pl.answer(f"Transferred {amt:.2f}. {a} now has {fmt(r['from_balance'])} and {b} has {fmt(r['to_balance'])}.", keys=[fmt(r["from_balance"]), fmt(r["to_balance"])])
    return None


def lg_balance(D, Pl, rng):
    names = sorted(v["name"] for v in D.state["acc"].values()); ks = rng.sample(names, rng.randint(1, 2))
    Pl.user(f"What's the balance of {' and '.join(ks)}?")
    ids = _acc_ids(D, Pl)
    bs = Pl.par([(D, "balance", {D.ap: ids[k]}) for k in ks])
    Pl.answer("; ".join(f"{b['name']}: {fmt(b['balance'])}" for b in bs) + ".", keys=[fmt(b["balance"]) for b in bs])
    return None


def lg_tag_biggest(D, Pl, rng):
    accs = sorted({v["account"] for v in D.state["tx"].values()}); a = rng.choice(accs); nm = D.state["acc"][a]["name"]
    tag = rng.choice(["food", "utilities", "transport", "leisure", "health"])
    Pl.user(f"Find the biggest expense in my {nm} account and tag it as {tag}.")
    ids = _acc_ids(D, Pl)
    h = Pl.call(D, "history", **{D.ap: ids[nm]})["transactions"]
    big = min(h, key=lambda x: x["amount"])
    r = Pl.call(D, "tag", transaction_id=big["id"], tag=tag)
    Pl.answer(f"The biggest expense in {nm} is {fmt(-big['amount'])} to {big['payee']} ({big['id']})" + ("; it was already tagged " + tag + "." if r.get("changed") is False else f"; tagged it {tag}."),
              keys=[big["id"]])
    return None


def lg_sweep(D, Pl, rng):
    names = sorted(v["name"] for v in D.state["acc"].values()); a, b = rng.sample(names, 2); keep = rng.choice([50, 100, 200])
    Pl.user(f"Leave {keep} in {a} and move the rest to {b}.")
    ids = _acc_ids(D, Pl)
    bal = Pl.call(D, "balance", **{D.ap: ids[a]})["balance"]
    if bal <= keep:
        Pl.answer(f"{a} only has {fmt(bal)}, which is not more than {keep}, so there is nothing to move.", keys=[fmt(bal)]); return None
    amt = round(bal - keep, 2)
    r = Pl.call(D, "transfer", **{"from_" + D.ap: ids[a], "to_" + D.ap: ids[b], "amount": amt})
    Pl.answer(f"Moved {fmt(amt)} from {a} to {b}; {a} now has {fmt(r['from_balance'])}.", keys=[fmt(amt)])
    return None


# ====================================================================== calendar
TITLES = ["Standup", "Design review", "1:1 with Priya", "Dentist", "Budget sync", "Lunch with Omar", "Yoga", "Vendor call", "Sprint planning", "Book club"]


def _hm(m): return f"{m // 60:02d}:{m % 60:02d}"


def _mins(s): h, m = s.split(":"); return int(h) * 60 + int(m)


class Calendar(Domain):
    NAME = "calendar"
    DAYS = ["2027-03-01", "2027-03-02", "2027-03-03", "2027-03-04", "2027-03-05"]

    def build(self, rng):
        self.state = dict(ev={})
        for d in self.DAYS:
            t = 8 * 60 + rng.choice([0, 30, 60])
            for _ in range(rng.randint(1, 4)):
                t += rng.choice([0, 30, 60, 90]); dur = rng.choice([30, 30, 60, 60, 90])
                if t + dur > 18 * 60: break
                self.state["ev"][self.new_id("evt")] = dict(title=rng.choice(TITLES), date=d, start=_hm(t), duration_min=dur); t += dur
        self.initial = set(self.state["ev"])

    def canon(self): return dict(ev=sorted((k if k in self.initial else "new", v["title"], v["date"], v["start"], v["duration_min"]) for k, v in self.state["ev"].items()))

    def make_tools(self, vr):
        ip = self.pick(["event_id", "id"]); self.ip = ip
        return [Tool("list", self.pick(["list_events", "events_on", "day_agenda"]), "List the events on a date (YYYY-MM-DD).",
                     [P("date", "string", "YYYY-MM-DD")], self._list, False),
                Tool("create", self.pick(["create_event", "schedule_event", "add_event"]), "Create an event. Fails if it overlaps an existing event.",
                     [P("title", "string", "event title"), P("date", "string", "YYYY-MM-DD"), P("start", "string", "HH:MM, 24h"), P("duration_min", "integer", "length in minutes")],
                     self._create, True),
                Tool("move", self.pick(["move_event", "reschedule_event", "shift_event"]), "Move an event to a new date and start time (keeps its length).",
                     [P(ip, "string", "event id"), P("date", "string", "YYYY-MM-DD"), P("start", "string", "HH:MM")], self._move, True),
                Tool("cancel", self.pick(["cancel_event", "delete_event", "remove_event"]), "Cancel an event.", [P(ip, "string", "event id")], self._cancel, True),
                Tool("free", self.pick(["free_slots", "find_free_time", "open_slots"]), "Start times (on the half hour, 08:00-18:00) where a block of the given length fits.",
                     [P("date", "string", "YYYY-MM-DD"), P("duration_min", "integer", "length in minutes")], self._free, False)]

    def _chk(self, date, start=None):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date): raise ToolError("date must be YYYY-MM-DD")
        if start is not None and not re.fullmatch(r"\d{2}:\d{2}", start): raise ToolError("start must be HH:MM")

    def _overlap(self, date, s, dur, skip=None):
        for k, v in sorted(self.state["ev"].items()):
            if k == skip or v["date"] != date: continue
            a = _mins(v["start"])
            if s < a + v["duration_min"] and a < s + dur: return k, v
        return None

    def _list(self, date):
        self._chk(date)
        return {"date": date, "events": [dict(id=k, title=v["title"], start=v["start"], duration_min=v["duration_min"]) for k, v in sorted(self.state["ev"].items(), key=lambda kv: (kv[1]["start"], kv[0])) if v["date"] == date]}

    def _create(self, title, date, start, duration_min):
        self._chk(date, start)
        o = self._overlap(date, _mins(start), duration_min)
        if o: raise ToolError(f"overlaps '{o[1]['title']}' ({o[1]['start']}, {o[1]['duration_min']} min)", conflict_id=o[0])
        k = self.new_id("evt"); self.state["ev"][k] = dict(title=title, date=date, start=start, duration_min=duration_min)
        return {"ok": True, "id": k, "title": title, "date": date, "start": start}

    def _move(self, **a):
        k = a[self.ip]; self._chk(a["date"], a["start"])
        v = self.state["ev"].get(k)
        if v is None: raise ToolError(f"no event {k}")
        if v["date"] == a["date"] and v["start"] == a["start"]: return {"ok": True, "changed": False, "message": "event is already at that time"}
        o = self._overlap(a["date"], _mins(a["start"]), v["duration_min"], skip=k)
        if o: raise ToolError(f"overlaps '{o[1]['title']}' ({o[1]['start']})", conflict_id=o[0])
        v["date"], v["start"] = a["date"], a["start"]; return {"ok": True, "changed": True, "id": k, "date": v["date"], "start": v["start"]}

    def _cancel(self, **a):
        v = self.state["ev"].pop(a[self.ip], None)
        if v is None: raise ToolError(f"no event {a[self.ip]}")
        return {"ok": True, "cancelled": a[self.ip], "title": v["title"]}

    def _free(self, date, duration_min):
        self._chk(date)
        return {"date": date, "starts": [_hm(t) for t in range(8 * 60, 18 * 60 - duration_min + 1, 30) if not self._overlap(date, t, duration_min)][:8]}

    def tasks(self): return [(cal_book, 3), (cal_move, 2), (cal_cancel, 1.5), (cal_agenda, 1.5)]


def _nice(d): return {"2027-03-01": "Monday March 1", "2027-03-02": "Tuesday March 2", "2027-03-03": "Wednesday March 3", "2027-03-04": "Thursday March 4", "2027-03-05": "Friday March 5"}[d]


def cal_book(D, Pl, rng):
    d = rng.choice(D.DAYS); dur = rng.choice([30, 60]); title = rng.choice(["Call with bank", "Haircut", "Review PR", "Coffee with Ana", "Pick up parcel"])
    evs = [v for v in D.state["ev"].values() if v["date"] == d]
    want = rng.choice([v["start"] for v in evs]) if evs and rng.random() < 0.5 else _hm(rng.choice(range(8 * 60, 17 * 60, 30)))
    Pl.user(f"Put '{title}' on my calendar for {_nice(d)} at {want}, {dur} minutes. If that clashes, take the first free slot that day instead.")
    r = Pl.call(D, "create", title=title, date=d, start=want, duration_min=dur)
    if "error" in r:
        f = Pl.call(D, "free", date=d, duration_min=dur)
        if not f["starts"]: Pl.answer(f"{want} clashes and there is no free {dur}-minute slot on {d}.", keys=[d]); return None
        r = Pl.call(D, "create", title=title, date=d, start=f["starts"][0], duration_min=dur)
        Pl.answer(f"{want} clashed with another event, so I booked '{title}' at {r['start']} on {d} instead (id {r['id']}).", keys=[r["start"]])
    else:
        Pl.answer(f"Booked '{title}' on {d} at {want} (id {r['id']}).", keys=[want])
    return None


def cal_move(D, Pl, rng):
    evs = sorted(D.state["ev"].items())
    if not evs: raise Skip("cal")
    k, v = rng.choice(evs); d2 = rng.choice(D.DAYS)
    Pl.user(f"Move my '{v['title']}' on {_nice(v['date'])} (the one at {v['start']}) to {_nice(d2)}, earliest time that works.")
    l = Pl.call(D, "list", date=v["date"])
    eid = next(e["id"] for e in l["events"] if e["title"] == v["title"] and e["start"] == v["start"])
    f = Pl.call(D, "free", date=d2, duration_min=v["duration_min"])
    if not f["starts"]: Pl.answer(f"There's no free {v['duration_min']}-minute slot on {d2}; I left the event where it is.", keys=[d2]); return None
    r = Pl.call(D, "move", **{D.ip: eid, "date": d2, "start": f["starts"][0]})
    if "error" in r:
        Pl.answer(f"Could not move it: {r['error']}.", keys=[]); return None
    Pl.answer(f"Moved '{v['title']}' to {d2} at {f['starts'][0]}." if r.get("changed") is not False else f"'{v['title']}' is already at {f['starts'][0]} on {d2}.", keys=[f["starts"][0]])
    return None


def cal_cancel(D, Pl, rng):
    d = rng.choice(D.DAYS)
    evs = [v for v in D.state["ev"].values() if v["date"] == d]
    if not evs: raise Skip("cal")
    t = rng.choice(evs)["title"]
    Pl.user(f"Cancel every '{t}' on {_nice(d)}.")
    l = Pl.call(D, "list", date=d)
    ids = [e["id"] for e in l["events"] if e["title"] == t]
    Pl.par([(D, "cancel", {D.ip: i}) for i in ids])
    Pl.answer(f"Cancelled {len(ids)} '{t}' event(s) on {d}: {', '.join(ids)}.", keys=ids)
    return None


def cal_agenda(D, Pl, rng):
    ds = rng.sample(D.DAYS, rng.randint(1, 2))
    Pl.user(f"What's on my calendar on {' and '.join(_nice(d) for d in ds)}?")
    ls = Pl.par([(D, "list", {"date": d}) for d in ds])
    parts, keys = [], []
    for d, l in zip(ds, ls):
        parts.append(f"{d}: " + (", ".join(f"{e['start']} {e['title']}" for e in l["events"]) or "nothing"))
        keys += [e["title"] for e in l["events"]]
    Pl.answer("; ".join(parts) + ".", keys=keys)
    return None


BESPOKE_DOMAINS = [Shell, Sheets, KV, Ledger, Calendar]
