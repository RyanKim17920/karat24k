"""Building blocks of the SFT episodes (episode_sft.py): service names, error rendering, the planner with masked wrong calls, and the turns
that need no call because no listed tool fits or a required value is missing.

Error results are rendered in one style per episode: compact JSON {"error": ...}, "Error during execution: <msg>" (the plain-text form that
the BFCL harness executor returns), "Error: <msg>", or Python TypeError text for schema errors ("f() got an unexpected keyword argument 'x'").
In the exec and pytype styles the function name can carry a service class ("Stockroom.find_parts()"). Successful results stay JSON.
"""
import re
from .core import dumps
from .planner import Planner, fmt
from .entity import Skip, _pick_rec, _say, _find, _new_name

N_DIS_W = [0.08, 0.12, 0.15, 0.17, 0.16, 0.13, 0.10, 0.09]     # 0..7 distractor domains

SERVICE = {"home": "smart-home devices", "stock": "stockroom parts", "notebook": "notes", "board": "a task board", "library": "library books and loans",
           "issues": "an issue tracker", "contacts": "an address book", "samples": "lab samples", "expenses": "expense reports",
           "useradmin": "user accounts", "pantry": "pantry ingredients", "garden": "garden plants", "assets": "IT assets",
           "music": "music tracks and playlists", "classes": "fitness classes", "mailbox": "email", "shell": "files in a virtual file system",
           "sheets": "a spreadsheet", "kvstore": "a key-value store", "ledger": "bank accounts and transfers", "calendar": "calendar events",
           "calc": "arithmetic and geometry calculations", "units": "unit conversions", "textkit": "text and weekday utilities"}
SVC_TITLE = {"home": "HomeHub", "stock": "Stockroom", "notebook": "Notebook", "board": "TaskBoard", "library": "Library", "issues": "IssueTracker",
             "contacts": "AddressBook", "samples": "LabSamples", "expenses": "Expenses", "useradmin": "UserAdmin", "pantry": "Pantry",
             "garden": "GardenLog", "assets": "AssetRegistry", "music": "MusicLibrary", "classes": "StudioClasses", "mailbox": "Mailbox",
             "shell": "VirtualFS", "sheets": "Sheet", "kvstore": "KVStore", "ledger": "Ledger", "calendar": "Calendar",
             "calc": "Calculator", "units": "UnitConverter", "textkit": "TextTools"}
BLURB_FMT = ["Part of the {T} service, which manages {s}. {d}", "[{T}] {d}", "{T} API ({s}): {d}", "This function belongs to {T}, a service for {s}. {d}"]

# ---------------------------------------------------------------------------------------------------------------- error surface
ERR_STYLES = [("json", 0.45), ("exec", 0.25), ("plain", 0.15), ("pytype", 0.15)]
_UNEXP = re.compile(r"^(\S+): unexpected parameter '([^']+)'$")
_MISS = re.compile(r"^(\S+): missing required parameter '([^']+)'$")


def render_result(r, style, cls=None):
    """result dict -> tool_response text. Errors get the error style of the episode, everything else stays compact JSON.
    cls = service class name put in front of the function name of exec / pytype schema errors."""
    if not (isinstance(r, dict) and "error" in r) or style == "json": return dumps(r)
    msg = str(r["error"]); extra = {k: v for k, v in r.items() if k != "error"}
    if style == "pytype":
        m = _UNEXP.match(msg) or _MISS.match(msg)
        if m and _UNEXP.match(msg): msg = f"TypeError: {m.group(1)}() got an unexpected keyword argument '{m.group(2)}'"
        elif m: msg = f"TypeError: {m.group(1)}() missing 1 required positional argument: '{m.group(2)}'"
        else: msg = "Error: " + msg
    elif style == "exec":
        m = _UNEXP.match(msg); n = _MISS.match(msg)
        if m: msg = f"{m.group(1)}() got an unexpected keyword argument '{m.group(2)}'"
        elif n: msg = f"{n.group(1)}() missing 1 required positional argument: '{n.group(2)}'"
        msg = "Error during execution: " + msg
    else: msg = "Error: " + msg
    if cls and style in ("exec", "pytype"):
        msg = re.sub(r"(Error during execution: |TypeError: )([A-Za-z_][\w]*)\(\)", lambda m: f"{m.group(1)}{cls}.{m.group(2)}()", msg, count=1)
    if extra: msg += " (" + ", ".join(f"{k}: {fmt(v)}" for k, v in extra.items()) + ")"
    return msg


ODD_ID = ["ref", "handle", "record_key", "uid", "item_ref", "code", "key_id"]
ODD_Q = ["contains", "match", "pattern", "needle", "term", "words", "text_filter"]
OBVIOUS_ID = ["id", "{n}_id"]
OBVIOUS_Q = ["query", "name", "search", "keyword"]
WRONG_PARAMS = ["path", "query", "name", "id", "item", "value", "text", "key", "target", "record_id", "item_id", "search", "q", "filter", "field", "title", "label"]


class SftPlanner(Planner):
    """Planner + error rendering + at most one wrong call before a real step. The wrong call and its error result stay in the context with
    train=False, so the loss sees only the corrected call. Two kinds: an own mistake (fault) and, on sigfix episodes, a call that
    contradicts the listed signature (sig_mode rename | drop | othertool)."""

    def __init__(self, sim, rng, err_style="json", fault=False, cls_prefix=False, D=None, sig_mode=None):
        super().__init__(sim, rng); self.err_style = err_style; self.fault_left = 1 if fault else 0; self.n_faults = 0
        self.cls_prefix, self.D, self.sig_mode = cls_prefix, D, sig_mode
        self.sig_left = 1 if sig_mode in ("rename", "drop", "othertool") else 0; self.n_sig = 0

    def _render(self, name, r):
        cls = SVC_TITLE[self.sim.by_name[name][0].NAME] if (self.cls_prefix and name in self.sim.by_name) else None
        return render_result(r, self.err_style, cls)

    def _fault(self, calls):
        """(name, arguments) of an own mistake: an argument renamed to a name that is not in the schema, or a required one left out. None if there is none."""
        c = self.rng.choice(calls); d, t = self.sim.by_name[c["name"]]
        names = {p["name"] for p in t.params}; req = [p["name"] for p in t.params if p["required"] and p["name"] in c["arguments"]]
        a = dict(c["arguments"])
        if a and (not req or self.rng.random() < 0.65):
            k = self.rng.choice(sorted(a)); w = [x for x in WRONG_PARAMS if x not in names and x != k]
            a = {(self.rng.choice(w) if kk == k else kk): v for kk, v in a.items()}
        elif req: a.pop(self.rng.choice(req))
        else: return None
        return c["name"], a

    def _sig_wrong(self, nc):
        """(name, arguments) of a call that contradicts the listed signature, or None if no call of this step can be changed that way."""
        D, rng = self.D, self.rng; n = D.NOUN.replace(" ", "_")
        for c in nc:
            if c["name"] not in self.sim.by_name: continue
            d, t = self.sim.by_name[c["name"]]
            if d is not D: continue
            a = c["arguments"]; names = {p["name"] for p in t.params}
            if self.sig_mode == "rename":
                ks = [k for k in a if k in (D.idp, D.qp)]
                if not ks: continue
                k = ks[0]; obv = [x.format(n=n) for x in (OBVIOUS_ID if k == D.idp else OBVIOUS_Q)]; obv = [x for x in obv if x not in names]
                w = rng.choice(obv)
                return c["name"], {(w if kk == k else kk): v for kk, v in a.items()}
            if self.sig_mode == "drop":
                ex = rng.choice([("limit", 10), ("exact", True), ("case_sensitive", False), ("fields", "all"), ("verbose", True), ("sort_by", "name"), ("page", 1)])
                if ex[0] in names: continue
                return c["name"], {**a, ex[0]: ex[1]}
            if self.sig_mode == "othertool" and t.key == "search" and D.qp in a and isinstance(a[D.qp], str):
                if rng.random() < 0.5: g = D.tool("get"); return g.name, {D.idp: a[D.qp]}
                fake = rng.choice([f"get_{n}_by_name", f"lookup_{n}", f"{n}_by_title", f"find_{n}_named"])
                if fake in self.sim.by_name: continue
                return fake, {"name": a[D.qp]}
        return None

    def _before_step(self, calls):
        """maybe put one wrong call and its error in front of this step"""
        wrong = None
        if self.sig_left: wrong = self._sig_wrong(calls)
        if wrong is not None: self.sig_left = 0; self.n_sig += 1
        elif self.fault_left and self.rng.random() < 0.5:
            wrong = self._fault(calls)
            if wrong is not None: self.fault_left = 0; self.n_faults += 1
        if wrong is None: return
        name, args = wrong; r, changed = self.sim.call(name, args)
        if "error" not in r or changed: raise Skip("wrong call did not error")
        call = dict(name=name, arguments=args); txt = self._render(name, r)
        self.turns.append(dict(role="assistant", content="", calls=[call], think=self._note([call]), train=False))
        self.turns.append(dict(role="tool", content=txt)); self.seen.append(txt)
        self._last_err = txt; self._last_nochange = False

    def direct(self, text, think, kind="nocall"):
        """a turn answered without any call."""
        self.turns.append(dict(role="assistant", content=text, think=think)); self.goals[-1]["kind"] = kind
        self._last_err = None; self._last_nochange = False
        return self


# ---------------------------------------------------------------------------------------------------------------- no-call content
TH_DIRECT = ["No tool is needed for this; answering directly.", "This doesn't need any of the tools.", "I can answer this without calling a function."]
TH_NOFIT = ["None of the listed tools can do this, so I say so instead of calling one.", "No available function fits this request.",
            "The tools don't support this operation; no call."]
TH_ASK = ["A required value is missing; asking for it before calling anything.", "I need one more detail before I can make the call."]
WORDS = ["lantern", "harbor", "pepper", "velvet", "orbit", "meadow", "cobble", "thistle", "ripple", "granite", "saffron", "willow", "ember", "falcon",
         "quartz", "marble", "tundra", "juniper", "canyon", "biscuit", "puzzle", "anchor", "violet", "kettle", "summit"]


def _num(x):
    return f"{x:,.2f}".rstrip("0").rstrip(".") if isinstance(x, float) else f"{x:,}"


UNITS = [("kilometers", "miles", 0.621371), ("miles", "kilometers", 1.609344), ("kilograms", "pounds", 2.204623), ("pounds", "kilograms", 0.453592),
         ("liters", "US gallons", 0.264172), ("inches", "centimeters", 2.54), ("meters", "feet", 3.28084), ("hours", "minutes", 60)]
CHAT = [(["Hi!", "Hello there.", "Good morning!", "Hey, are you there?"], ["Hello! What can I help you with?", "Hi! What would you like to do?", "Good to hear from you. What do you need?"]),
        (["Thanks!", "Thank you, that's all for now.", "Perfect, thanks a lot.", "Great, appreciate it."], ["You're welcome!", "Glad I could help.", "Anytime. Let me know if you need anything else."]),
        (["Never mind, I'll do it later.", "OK, hold off on that for now."], ["Sure, I won't change anything.", "Okay, nothing has been changed."])]
# out-of-scope actions: (request phrasings, capability phrase, domains that WOULD cover it -> skip when listed)
OOS = [(["Order me a taxi to the train station.", "Can you get me a cab for 7 pm?"], "book rides", set()),
       (["Is it going to be sunny on Saturday afternoon?", "Will it rain this afternoon?"], "check the weather", set()),   # phrased so that it shares no 8-gram with BFCL
       (["Set an alarm for 6:30 tomorrow morning.", "Wake me up at 7 with an alarm."], "set alarms", {"calendar"}),
       (["Reserve a table for two at an Italian place tonight.", "Book us dinner somewhere nice on Friday."], "make restaurant reservations", {"calendar"}),
       (["Order a large pizza for delivery.", "Get me some sushi delivered."], "place food orders", {"pantry"}),
       (["What are today's top news headlines?", "Any big news this morning?"], "fetch the news", set()),
       (["Print the report I was working on.", "Send the quarterly summary to the printer."], "print documents", {"shell"}),
       (["Call a plumber about the leaking sink.", "Phone my sister for me."], "place phone calls", {"contacts"}),
       (["Schedule a parcel pickup for Friday.", "Where is my package right now?"], "handle parcel deliveries", set()),
       (["What's the euro to yen exchange rate today?", "How many dollars is 50 pounds at today's rate?"], "look up live exchange rates", set()),
       (["Install the latest version of the photo editor.", "Update my laptop's operating system."], "install software", {"assets"}),
       (["Find a dentist nearby with good reviews.", "Which pharmacies are open near me?"], "search for local businesses", set()),
       (["How many steps did I walk today?", "What was my heart rate during the run?"], "read fitness tracker data", {"classes"}),
       (["Start a video call with the design group.", "Join my 3 pm video meeting."], "start video calls", {"calendar"}),
       (["Translate my last note into German.", "Read my unread texts aloud."], "translate or read out messages", {"notebook", "mailbox"})]


def services(sim):
    names = [d.NAME for d in sim.domains]
    s = [SERVICE[n] for n in names]
    return s[0] if len(s) == 1 else ", ".join(s[:-1]) + " and " + s[-1]


def nofit_turn(D, Pl, rng, sim):
    """an operation on the primary entity domain that no listed tool supports -> say so."""
    names = {d.NAME for d in sim.domains}
    e = _pick_rec(D, rng); opts = ["rename", "undo"]
    ro = [f for f in D.FIELDS if not f.settable and f.kind in ("enum", "int", "num", "text", "date") and not (D.NAME == "stock" and f.name == "qty")]
    if ro: opts.append("readonly")
    if "sheets" not in names and "shell" not in names: opts.append("export")
    if not D.CAN_DELETE: opts.append("delete")
    if not D.CAN_CREATE: opts.append("create")
    k = rng.choice(opts); setp = [f.phrase for f in D.settable()]
    can = ("change the " + ", ".join(setp[:4]) + f" of a {D.NOUN}") if setp else f"look {D.NOUNS} up"
    if k == "rename":
        nm = _new_name(D, rng)
        q = _say(rng, ["Rename the {n} {a} to {b}.", "Change the {p} of {a} to '{b}'."], n=D.NOUN, a=e["name"], b=nm, p=D.NAME_PHRASE)
        a = f"There's no tool for changing a {D.NOUN}'s {D.NAME_PHRASE}, so I can't rename {e['name']}. The tools can {can}."
    elif k == "readonly":
        f = rng.choice(ro); v = f.rand(rng)
        q = _say(rng, ["Set the {f} of {a} to {v}.", "Change {a}'s {f} to {v}."], f=f.phrase, a=e["name"], v=fmt(v))
        a = f"None of the available tools can change the {f.phrase} of a {D.NOUN}; it can only be read." + (f" The tools can {can}." if setp else "")
    elif k == "undo":
        q = _say(rng, ["Undo the last change to {a}.", "Revert {a} to how it was yesterday."], a=e["name"])
        a = f"The tools don't keep a change history, so I can't undo or revert changes to {e['name']}. If you tell me the values you want, I can set them."
    elif k == "export":
        q = _say(rng, ["Export all {ns} to a CSV file.", "Make a PDF report of every {n}."], ns=D.NOUNS, n=D.NOUN)
        a = f"There's no export function among the tools, so I can't create that file. I can list or look up {D.NOUNS} for you instead."
    elif k == "delete":
        q = _say(rng, ["Delete the {n} {a}.", "Remove {a} completely."], n=D.NOUN, a=e["name"])
        a = f"None of the tools can delete a {D.NOUN}, so {e['name']} stays. I can {can} if that helps."
    else:
        nm = _new_name(D, rng)
        q = _say(rng, ["Add a new {n} called {b}.", "Create a {n} named {b}."], n=D.NOUN, b=nm)
        a = f"There's no tool for adding {D.NOUNS}, so I can't create {nm}. I can {can}."
    Pl.user(q, kind="nofit"); Pl.direct(a, rng.choice(TH_NOFIT), kind="nofit")


def askparam_turns(D, Pl, rng):
    """a required value is missing -> ask (no call) -> user supplies -> calls -> answer."""
    k = rng.choice(["set", "set", "lookup"] + (["create"] if D.CAN_CREATE and any(f.create for f in D.FIELDS) else []))
    if k == "set":
        fs = D.settable()
        if not fs: raise Skip("ask")
        e = _pick_rec(D, rng); f = rng.choice(fs); v = f.other(rng, e[f.name])
        Pl.user(_say(rng, ["Please change the {f} of {a}.", "I need to update {a}'s {f}.", "Can you set a new {f} for the {n} {a}?"], f=f.phrase, a=e["name"], n=D.NOUN))
        opts = f" Options: {', '.join(map(str, f.choices))}." if f.kind == "enum" else (f" It must be between {f.lo} and {f.hi}." if f.kind == "int" and f.lo is not None else "")
        Pl.direct(f"Sure. What should the new {f.phrase} of {e['name']} be?" + opts, rng.choice(TH_ASK), kind="clarify")
        Pl.user(_say(rng, ["{v}.", "Make it {v}.", "Set it to {v}, please."], v=fmt(v)))
        hit, _ = _find(D, Pl, e["name"], rng, partial_ok=False)
        r = Pl.par([D.set_call(hit["id"], f.name, v)])[0]
        if "error" in r: raise Skip("ask err")
        Pl.answer(f"Done: {e['name']} now has {f.phrase} {fmt(v)}." if r.get("changed") is not False else f"{e['name']} already had {f.phrase} {fmt(v)}; nothing changed.", keys=[v])
        return dict(id=hit["id"], name=e["name"], known={f.name: v})
    if k == "lookup":
        e = _pick_rec(D, rng); f = rng.choice(D.FIELDS)
        Pl.user(_say(rng, ["What's the {f} of the {n}?", "Can you look up the {f} for me?", "Tell me the {f}."], f=f.phrase, n=D.NOUN))
        Pl.direct(f"Which {D.NOUN} do you mean? Please give me its {D.NAME_PHRASE}.", rng.choice(TH_ASK), kind="clarify")
        Pl.user(_say(rng, ["{a}.", "The one called {a}.", "{a}, please."], a=e["name"]))
        hit, _ = _find(D, Pl, e["name"], rng)
        val = hit[f.name] if f.name in hit else Pl.call(D, "get", **{D.idp: hit["id"]})[D.NOUN.replace(" ", "_")][f.name]
        Pl.answer(f"The {f.phrase} of {e['name']} is {fmt(val)}{f.unit}.", keys=[val])
        return dict(id=hit["id"], name=e["name"], known={f.name: val})
    nm = _new_name(D, rng); req = [f for f in D.FIELDS if f.create]; vals = {f.name: f.rand(rng) for f in req}
    Pl.user(_say(rng, ["Add a new {n} called {b}.", "Please create a {n} named {b}."], n=D.NOUN, b=nm))
    ask = " and ".join(f.phrase + (f" ({', '.join(map(str, f.choices))})" if f.kind == "enum" else "") for f in req)
    Pl.direct(f"I can do that. What {ask} should {nm} have?", rng.choice(TH_ASK), kind="clarify")
    Pl.user(", ".join(f"{f.phrase} {fmt(vals[f.name])}" for f in req).capitalize() + ".")
    r = Pl.call(D, "create", name=nm, **vals)
    if "error" in r: raise Skip("create err")
    rid = r["created"]["id"]
    Pl.answer(f"Created {nm} with id {rid}.", keys=[rid])
    return dict(id=rid, name=nm, known=dict(r["created"]))
