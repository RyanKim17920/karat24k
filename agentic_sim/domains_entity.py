"""16 entity-collection domains (see entity.py). None of them mirrors a BFCL multi-turn API class (GorillaFileSystem, MessageAPI,
TwitterAPI, TicketAPI, TradingBot, TravelAPI, VehicleControlAPI, MathAPI) or a tau-bench domain (airline, retail, telecom)."""
from .core import Tool, ToolError, P
from .entity import EntityDomain, F, Skip, _find, _pick_rec, _say
from .planner import fmt

PEOPLE = ["amara", "bastian", "chen", "dalia", "emeka", "farah", "goran", "hana", "ivo", "jun", "kemal", "lucia", "mateo", "nadia", "oskar", "priya"]
ROOMS = ["kitchen", "living room", "bedroom", "office", "garage", "hallway", "bathroom", "porch"]


# ---------------------------------------------------------------------- 1 smart home
class Home(EntityDomain):
    NAME = "home"; NOUN, NOUNS, IDP = "device", "devices", "dev"
    NAMES = ["Ceiling Lamp", "Desk Lamp", "Floor Lamp", "Porch Light", "Hall Light", "Wall Heater", "Space Heater", "Ceiling Fan", "Box Fan",
             "Window Blind", "Garden Sprinkler", "Smart Plug", "Coffee Plug", "Kitchen Speaker", "Bedside Speaker", "Air Purifier", "Dehumidifier"]
    FIELDS = [F("room", "enum", choices=ROOMS, settable=True, filt=True, show=True, create=True), F("power", "enum", choices=["on", "off"], settable=True, filt=True, show=True),
              F("level", "int", phrase="level", lo=0, hi=100, settable=True, unit="%"), F("firmware", "text", pool=["2.1.0", "2.3.4", "3.0.1", "3.2.0"])]

    def extra_tools(self, vr):
        return [Tool("toggle", self.pick(["toggle_power", "flip_switch", "toggle_device"]), "Flip the power state of a device (on becomes off, off becomes on).",
                     [P(self.idp, "string", "the device id")], self._toggle, True)]

    def _toggle(self, **a):
        r = self._get(a[self.idp]); r["power"] = "off" if r["power"] == "on" else "on"
        return {"id": r["id"], "power": r["power"]}

    def extra_tasks(self): return [(t_home_ensure, 2.0)]


def t_home_ensure(D, Pl, rng):
    """non-idempotent toggle: read the state first, flip only when needed."""
    e = _pick_rec(D, rng); want = rng.choice(["on", "off"])
    Pl.user(_say(rng, ["Make sure the {n} is {w}. Use the toggle.", "I want the {n} {w}; flip it only if it isn't already."], n=e["name"], w=want))
    hit, _ = _find(D, Pl, e["name"], rng, partial_ok=False)
    if hit["power"] == want:
        Pl.answer(f"The {e['name']} is already {want}, so I didn't toggle it.", keys=[want]); return dict(id=hit["id"], name=e["name"], known={"power": want})
    r = Pl.call(D, "toggle", **{D.idp: hit["id"]})
    Pl.answer(f"The {e['name']} was {hit['power']}; I toggled it and it is now {r['power']}.", keys=[want])
    return dict(id=hit["id"], name=e["name"], known={"power": want})


# ---------------------------------------------------------------------- 2 stockroom inventory
class Stock(EntityDomain):
    NAME = "stock"; NOUN, NOUNS, IDP = "part", "parts", "prt"
    NAMES = ["Hex Bolt M6", "Hex Bolt M8", "Wing Nut M6", "Steel Washer", "Rubber Gasket", "Copper Pipe 15mm", "Copper Pipe 22mm", "PVC Elbow",
             "Cable Tie Pack", "Fuse 5A", "Fuse 10A", "LED Strip 1m", "Drill Bit 6mm", "Drill Bit 8mm", "Sanding Disc", "Hinge Pair", "Zip Bag Pack"]
    FIELDS = [F("bin", "enum", phrase="storage bin", choices=["A1", "A2", "B1", "B2", "C1", "C3"], settable=True, filt=True, create=True),
              F("qty", "int", phrase="quantity on hand", lo=0, hi=400), F("reorder_level", "int", phrase="reorder level", lo=5, hi=60, settable=True),
              F("supplier", "enum", choices=["Ferro", "Quickparts", "Nordbolt", "Hartwell"], filt=True, settable=True)]

    def extra_tools(self, vr):
        return [Tool("adjust", self.pick(["adjust_quantity", "change_stock", "stock_adjust"]),
                     "Add (positive delta) or remove (negative delta) units of a part. Fails if the quantity would drop below zero.",
                     [P(self.idp, "string", "the part id"), P("delta", "integer", "units to add (>0) or remove (<0)")], self._adjust, True)]

    def _adjust(self, **a):
        r = self._get(a[self.idp]); d = a["delta"]
        if d == 0: raise ToolError("delta must be non-zero")
        if r["qty"] + d < 0: raise ToolError(f"insufficient quantity: only {r['qty']} on hand", available=r["qty"])
        r["qty"] += d
        return {"id": r["id"], "qty": r["qty"], "delta": d}

    def extra_tasks(self): return [(t_stock_take, 2.5)]


def t_stock_take(D, Pl, rng):
    e = _pick_rec(D, rng); short = rng.random() < 0.4 and e["qty"] > 0
    n = e["qty"] + rng.randint(1, 30) if short else rng.randint(1, max(1, min(40, e["qty"])))
    if e["qty"] == 0 and not short: raise Skip("empty")
    Pl.user(_say(rng, ["Take {n} units of {p} out of stock. If there aren't enough, take whatever is left.",
                       "Remove {n} x {p} from inventory (or all remaining if fewer)."], n=n, p=e["name"]))
    hit, _ = _find(D, Pl, e["name"], rng, partial_ok=False)
    r = Pl.call(D, "adjust", **{D.idp: hit["id"], "delta": -n})
    if "error" in r:
        avail = r["available"]
        if avail == 0:
            Pl.answer(f"{e['name']} has none on hand, so nothing was removed.", keys=[0]); return None
        r = Pl.call(D, "adjust", **{D.idp: hit["id"], "delta": -avail})
        Pl.answer(f"Only {avail} of {e['name']} were on hand; I removed all {avail}. Quantity is now {r['qty']}.", keys=[avail])
    else:
        Pl.answer(f"Removed {n} x {e['name']}; {r['qty']} remain.", keys=[r["qty"]])
    return dict(id=hit["id"], name=e["name"], known={"qty": r["qty"]})


# ---------------------------------------------------------------------- 3 notebook
class Notebook(EntityDomain):
    NAME = "notebook"; NOUN, NOUNS, IDP = "note", "notes", "nt"; NAME_PHRASE = "title"
    NAMES = ["Grocery Ideas", "Trip Packing", "Book Quotes", "Garden Plan", "Meeting Prep", "Gift List", "Workout Log", "Recipe Tweaks",
             "Reading Queue", "Project Ideas", "Budget Draft", "Garden Notes", "Trip Budget", "Meeting Notes", "Movie List"]
    FIELDS = [F("notebook", "enum", choices=["personal", "work", "travel", "home"], settable=True, filt=True, show=True),
              F("pinned", "bool", settable=True, filt=False), F("color", "enum", choices=["none", "yellow", "green", "blue", "pink"], settable=True),
              F("word_count", "int", phrase="word count", lo=10, hi=900)]

    def extra_tools(self, vr):
        return [Tool("append", self.pick(["append_to_note", "add_note_text", "note_append"]), "Append text to the end of a note. Returns the new word count.",
                     [P(self.idp, "string", "the note id"), P("text", "string", "text to append")], self._append, True)]

    def _append(self, **a):
        r = self._get(a[self.idp]); r["word_count"] += len(a["text"].split())
        r.setdefault("appended", []).append(a["text"])
        return {"id": r["id"], "word_count": r["word_count"]}

    def extra_tasks(self): return [(t_note_append, 1.5)]


def t_note_append(D, Pl, rng):
    e = _pick_rec(D, rng); txt = rng.choice(["buy more batteries", "call the plumber on Monday", "check the warranty", "ask Lucia about dates",
                                              "book the train early", "water plants twice"])
    Pl.user(f"Add the line \"{txt}\" to my note {e['name']} and tell me the new word count.")
    hit, _ = _find(D, Pl, e["name"], rng)
    r = Pl.call(D, "append", **{D.idp: hit["id"], "text": txt})
    Pl.answer(f"Added it. {e['name']} now has {r['word_count']} words.", keys=[r["word_count"]])
    return dict(id=hit["id"], name=e["name"], known={"word_count": r["word_count"]})


# ---------------------------------------------------------------------- 4 task board
class Board(EntityDomain):
    NAME = "board"; NOUN, NOUNS, IDP = "task", "tasks", "tsk"; NAME_PHRASE = "title"
    NAMES = ["Write release notes", "Fix login timeout", "Update onboarding doc", "Prepare demo", "Review budget", "Clean test data",
             "Draft newsletter", "Renew domain", "Order team lunch", "Migrate wiki pages", "Plan offsite", "Fix flaky export", "Archive old reports"]
    FIELDS = [F("project", "enum", choices=["apollo", "birch", "comet", "delta"], filt=True, show=True, create=True),
              F("status", "enum", choices=["todo", "doing", "review", "done"], settable=True, filt=True, show=True),
              F("priority", "enum", choices=["low", "medium", "high", "urgent"], settable=True, filt=True),
              F("assignee", "enum", choices=PEOPLE[:8], settable=True, filt=True), F("due", "date", phrase="due date", settable=True)]


# ---------------------------------------------------------------------- 5 library
class Library(EntityDomain):
    NAME = "library"; NOUN, NOUNS, IDP = "book", "books", "bk"; NAME_PHRASE = "title"; CAN_DELETE = False
    NAMES = ["The Salt Road", "Winter Orchard", "A Map of Tides", "The Quiet Engine", "Glass Harbor", "Notes on Rivers", "The Long Ferry",
             "Paper Lanterns", "The Copper Hour", "Fields of Iron", "The Quiet Harbor", "Small Gods of Rain", "A Year of Bread", "The Night Ferry"]
    FIELDS = [F("author", "text", pool=["R. Okafor", "M. Lindqvist", "T. Haddad", "S. Moreau", "K. Tanaka", "A. Petrov"], show=True, create=True),
              F("genre", "enum", choices=["novel", "history", "science", "poetry", "travel"], filt=True, settable=True),
              F("copies_available", "int", phrase="available copies", lo=0, hi=3), F("shelf", "enum", choices=["S1", "S2", "S3", "S4", "S5"], settable=True)]

    def build_extra(self, rng):
        self.state["loans"] = {}
        for _ in range(rng.randint(2, 4)):     # pre-existing loans (members M-100..M-999)
            b = rng.choice(sorted(self.recs)); m = _member(rng)
            if self.recs[b]["copies_available"] > 0:
                self.recs[b]["copies_available"] -= 1; self.state["loans"][self.new_id("loan")] = dict(book=b, member=m)

    def canon_extra(self, sub): return dict(loans=sorted((dict(book=sub(l["book"]), member=l["member"]) for l in self.state["loans"].values()), key=str))

    def extra_tools(self, vr):
        return [Tool("checkout", self.pick(["checkout_book", "lend_book", "borrow_book"]), "Lend a book to a member. Fails when no copy is available.",
                     [P(self.idp, "string", "the book id"), P("member_id", "string", "library member id, e.g. M-204")], self._checkout, True),
                Tool("return", self.pick(["return_book", "check_in_book", "close_loan"]), "Return a borrowed book by loan id.",
                     [P("loan_id", "string", "the loan id from the checkout")], self._return, True),
                Tool("loans", self.pick(["member_loans", "list_loans", "loans_for_member"]), "List the open loans of a member.",
                     [P("member_id", "string", "library member id")], self._loans, False)]

    def _checkout(self, **a):
        r = self._get(a[self.idp])
        if r["copies_available"] <= 0: raise ToolError(f"no copies of '{r['name']}' are available")
        lid = self.new_id("loan"); r["copies_available"] -= 1
        self.state["loans"][lid] = dict(book=r["id"], member=a["member_id"])
        return {"loan_id": lid, "book_id": r["id"], "member_id": a["member_id"], "due": "2027-02-14"}

    def _return(self, **a):
        l = self.state["loans"].pop(a["loan_id"], None)
        if l is None: raise ToolError(f"no open loan {a['loan_id']}")
        self.recs[l["book"]]["copies_available"] += 1
        return {"returned": a["loan_id"], "book_id": l["book"]}

    def _loans(self, **a):
        return {"member_id": a["member_id"], "loans": [dict(loan_id=k, book_id=v["book"], title=self.recs[v["book"]]["name"]) for k, v in sorted(self.state["loans"].items()) if v["member"] == a["member_id"]]}

    def extra_tasks(self): return [(t_lib_checkout, 2.0), (t_lib_swap, 1.2)]


def _member(rng): return f"M-{rng.randint(100, 999)}"


def t_lib_checkout(D, Pl, rng):
    e = _pick_rec(D, rng); m = _member(rng)
    Pl.user(_say(rng, ["Check out {t} for member {m}.", "Member {m} wants to borrow {t}. Please lend it."], t=e["name"], m=m))
    hit, _ = _find(D, Pl, e["name"], rng)
    r = Pl.call(D, "checkout", **{D.idp: hit["id"], "member_id": m})
    if "error" in r:
        Pl.answer(f"{e['name']} has no available copies right now, so it couldn't be lent to {m}.", keys=[e["name"]]); return None
    Pl.answer(f"Lent {e['name']} to {m}. Loan id {r['loan_id']}, due {r['due']}.", keys=[r["loan_id"]])
    return None


def t_lib_swap(D, Pl, rng):
    """member returns everything they have, then borrows a new title (ids read from the loan listing)."""
    members = sorted({l["member"] for l in D.state["loans"].values()})
    if not members: raise Skip("lib")
    m = rng.choice(members); out = {l["book"] for l in D.state["loans"].values() if l["member"] == m}
    have = [r for r in D.recs.values() if r["copies_available"] > 0 and r["id"] not in out]
    if not have: raise Skip("lib")
    b2 = rng.choice(sorted(have, key=lambda r: r["id"]))
    Pl.user(f"Member {m} is returning whatever they have out and wants to borrow {b2['name']} instead.")
    r = Pl.call(D, "loans", member_id=m)
    for l in r["loans"]: Pl.call(D, "return", loan_id=l["loan_id"])
    hit, _ = _find(D, Pl, b2["name"], rng, partial_ok=False)
    c = Pl.call(D, "checkout", **{D.idp: hit["id"], "member_id": m})
    Pl.answer(f"Returned {', '.join(l['title'] for l in r['loans'])} and lent {b2['name']} to {m} (loan {c['loan_id']}).", keys=[c["loan_id"]])
    return None


# ---------------------------------------------------------------------- 6 issue tracker
class Issues(EntityDomain):
    NAME = "issues"; NOUN, NOUNS, IDP = "issue", "issues", "iss"; NAME_PHRASE = "title"
    NAMES = ["Crash on empty upload", "Slow search page", "Typo in footer", "Broken CSV export", "Login loop on Safari", "Wrong currency symbol",
             "Search ignores accents", "Upload stalls at 99%", "Footer overlaps menu", "Export drops last row", "Dark mode contrast", "Timezone drift in reports"]
    FIELDS = [F("state", "enum", choices=["open", "in_progress", "blocked", "closed"], settable=True, filt=True, show=True),
              F("severity", "enum", choices=["minor", "major", "critical"], settable=True, filt=True),
              F("owner", "enum", choices=PEOPLE[4:12], settable=True, filt=True), F("component", "enum", choices=["api", "web", "mobile", "billing"], filt=True, create=True),
              F("comments", "int", lo=0, hi=9)]

    def extra_tools(self, vr):
        return [Tool("comment", self.pick(["add_comment", "comment_on_issue", "post_issue_comment"]), "Add a comment to an issue.",
                     [P(self.idp, "string", "the issue id"), P("body", "string", "comment text")], self._comment, True)]

    def _comment(self, **a):
        r = self._get(a[self.idp]); r["comments"] += 1
        return {"id": r["id"], "comments": r["comments"]}

    def extra_tasks(self): return [(t_issue_triage, 2.0)]


def t_issue_triage(D, Pl, rng):
    e = _pick_rec(D, rng); who = rng.choice(D.fld("owner").choices)
    Pl.user(f"Assign the issue \"{e['name']}\" to {who}, move it to in_progress, and leave a comment saying {who} is on it.")
    hit, _ = _find(D, Pl, e["name"], rng)
    rid = hit["id"]
    if D.setter_style == "update":
        Pl.call(D, "update", **{D.idp: rid, "owner": who, "state": "in_progress"})
    else:
        Pl.par([D.set_call(rid, "owner", who), D.set_call(rid, "state", "in_progress")])
    Pl.call(D, "comment", **{D.idp: rid, "body": f"{who} is on it."})
    Pl.answer(f"{e['name']} ({rid}) is now assigned to {who}, in progress, with a comment added.", keys=[rid])
    return dict(id=rid, name=e["name"], known={"owner": who, "state": "in_progress"})


# ---------------------------------------------------------------------- 7 address book
class Contacts(EntityDomain):
    NAME = "contacts"; NOUN, NOUNS, IDP = "contact", "contacts", "ct"
    NAMES = ["Ada Mensah", "Ben Kowalski", "Carla Ruiz", "Dev Patel", "Elif Demir", "Femi Adeyemi", "Greta Holm", "Hugo Lambert", "Iris Novak",
             "Jonas Berg", "Kira Sato", "Leo Ferreira", "Mila Horvat", "Ada Lambert", "Ben Sato"]
    FIELDS = [F("phone", "text", pool=["555-0141", "555-0178", "555-0102", "555-0199", "555-0123", "555-0166"], settable=True),
              F("company", "enum", choices=["Arbor Labs", "Kestrel Co", "Lumen Works", "Pine Studio"], filt=True, settable=True, show=True),
              F("group", "enum", choices=["family", "friends", "work", "clients"], filt=True, settable=True), F("city", "enum", choices=["Lisbon", "Oslo", "Austin", "Pune", "Accra"], filt=True)]


# ---------------------------------------------------------------------- 8 lab sample tracker
class Samples(EntityDomain):
    NAME = "samples"; NOUN, NOUNS, IDP = "sample", "samples", "smp"; NAME_PHRASE = "label"
    NAMES = ["Serum A7", "Serum B2", "Plasma C1", "Lysate D4", "Buffer E9", "Culture F3", "Culture G8", "Extract H5", "Plasma K2", "Lysate M6", "Buffer P1"]
    FIELDS = [F("freezer", "enum", choices=["F1", "F2", "F3", "F4"], settable=True, filt=True, show=True),
              F("status", "enum", choices=["stored", "in_use", "depleted", "discarded"], settable=True, filt=True),
              F("volume_ml", "num", phrase="volume", lo=0.5, hi=20.0, unit=" ml"), F("owner", "enum", choices=PEOPLE[8:14], filt=True, create=True)]

    def extra_tools(self, vr):
        return [Tool("draw", self.pick(["withdraw_volume", "draw_sample", "use_sample_volume"]), "Withdraw a volume (ml) from a sample. Fails if the sample holds less.",
                     [P(self.idp, "string", "the sample id"), P("ml", "number", "volume to withdraw in ml")], self._draw, True)]

    def _draw(self, **a):
        r = self._get(a[self.idp])
        if a["ml"] <= 0: raise ToolError("ml must be positive")
        if a["ml"] > r["volume_ml"] + 1e-9: raise ToolError(f"sample holds only {r['volume_ml']:.2f} ml", available=r["volume_ml"])
        r["volume_ml"] = round(r["volume_ml"] - a["ml"], 2)
        if r["volume_ml"] == 0: r["status"] = "depleted"
        return {"id": r["id"], "volume_ml": r["volume_ml"], "status": r["status"]}

    def extra_tasks(self): return [(t_sample_draw, 2.0)]


def t_sample_draw(D, Pl, rng):
    e = _pick_rec(D, rng); ml = round(rng.uniform(0.2, 6.0), 1)
    Pl.user(f"Withdraw {ml} ml from sample {e['name']} and tell me how much is left.")
    hit, _ = _find(D, Pl, e["name"], rng)
    r = Pl.call(D, "draw", **{D.idp: hit["id"], "ml": ml})
    if "error" in r:
        Pl.answer(f"Sample {e['name']} only holds {fmt(r['available'])} ml, so I didn't withdraw {ml} ml.", keys=[fmt(r["available"])]); return None
    Pl.answer(f"Withdrew {ml} ml from {e['name']}; {fmt(r['volume_ml'])} ml left.", keys=[fmt(r["volume_ml"])])
    return dict(id=hit["id"], name=e["name"], known={"volume_ml": r["volume_ml"]})


# ---------------------------------------------------------------------- 9 expense reports
class Expenses(EntityDomain):
    NAME = "expenses"; NOUN, NOUNS, IDP = "expense", "expenses", "exp"; NAME_PHRASE = "description"
    NAMES = ["Taxi to airport", "Hotel two nights", "Team dinner", "Conference pass", "Train ticket", "Printer toner", "Client lunch",
             "Parking garage", "Taxi to client", "Hotel one night", "Coffee for workshop", "Software license"]
    FIELDS = [F("category", "enum", choices=["travel", "meals", "lodging", "supplies", "software"], settable=True, filt=True),
              F("amount", "num", lo=8.0, hi=480.0, show=True, create=True), F("state", "enum", choices=["draft", "submitted", "approved", "rejected"], settable=True, filt=True),
              F("merchant", "text", pool=["CityCab", "Harbor Inn", "Nordic Rail", "Bistro 9", "OfficeHub"])]


# ---------------------------------------------------------------------- 10 user admin
class Accounts(EntityDomain):
    NAME = "useradmin"; NOUN, NOUNS, IDP = "user", "users", "u"; NAME_PHRASE = "username"
    NAMES = ["amara.k", "bastian.r", "chen.w", "dalia.m", "emeka.o", "farah.s", "goran.p", "hana.t", "ivo.d", "jun.l", "kemal.a", "lucia.v", "chen.l", "hana.m"]
    FIELDS = [F("role", "enum", choices=["viewer", "editor", "admin"], settable=True, filt=True, show=True),
              F("status", "enum", choices=["active", "suspended"], settable=True, filt=True), F("team", "enum", choices=["core", "data", "design", "ops"], settable=True, filt=True, create=True),
              F("last_login", "date", phrase="last login date")]

    def extra_tools(self, vr):
        return [Tool("reset", self.pick(["reset_password", "issue_reset_link", "send_password_reset"]), "Issue a password reset for a user; returns a reset code.",
                     [P(self.idp, "string", "the user id")], self._reset, False)]

    def _reset(self, **a):
        r = self._get(a[self.idp])
        if r["status"] == "suspended": raise ToolError(f"user {r['name']} is suspended; reactivate first")
        return {"id": r["id"], "reset_code": f"RC{(sum(map(ord, r['id'])) * 7919 + self.seed) % 90000 + 10000}"}

    def extra_tasks(self): return [(t_user_reset, 1.5)]


def t_user_reset(D, Pl, rng):
    e = _pick_rec(D, rng)
    Pl.user(f"{e['name']} is locked out. Send them a password reset; if the account is suspended, reactivate it first.")
    hit, _ = _find(D, Pl, e["name"], rng, partial_ok=False)
    r = Pl.call(D, "reset", **{D.idp: hit["id"]})
    if "error" in r:
        Pl.par([D.set_call(hit["id"], "status", "active")])
        r = Pl.call(D, "reset", **{D.idp: hit["id"]})
        Pl.answer(f"{e['name']} was suspended; I reactivated the account and issued reset code {r['reset_code']}.", keys=[r["reset_code"]])
    else:
        Pl.answer(f"Reset issued for {e['name']}: code {r['reset_code']}.", keys=[r["reset_code"]])
    return dict(id=hit["id"], name=e["name"], known={"status": "active"})


# ---------------------------------------------------------------------- 11 pantry
class Pantry(EntityDomain):
    NAME = "pantry"; NOUN, NOUNS, IDP = "ingredient", "ingredients", "ing"
    NAMES = ["Basmati Rice", "Brown Rice", "Rolled Oats", "Plain Flour", "Bread Flour", "Brown Sugar", "Olive Oil", "Coconut Milk", "Red Lentils",
             "Green Lentils", "Tomato Paste", "Chickpeas", "Black Beans", "Dried Basil"]
    FIELDS = [F("location", "enum", choices=["fridge", "freezer", "shelf", "cellar"], settable=True, filt=True, show=True),
              F("amount", "num", phrase="amount", lo=0.1, hi=5.0, unit=" kg"), F("expires", "date", phrase="expiry date", settable=True),
              F("brand", "text", pool=["Hearth", "Valley", "Sola", "Mill & Co"])]

    def extra_tools(self, vr):
        return [Tool("use", self.pick(["use_ingredient", "consume_ingredient", "take_from_pantry"]), "Use an amount (kg) of an ingredient. Fails if not enough is left.",
                     [P(self.idp, "string", "the ingredient id"), P("kg", "number", "amount to use in kg")], self._use, True)]

    def _use(self, **a):
        r = self._get(a[self.idp])
        if a["kg"] <= 0: raise ToolError("kg must be positive")
        if a["kg"] > r["amount"] + 1e-9: raise ToolError(f"only {r['amount']:.2f} kg left", available=r["amount"])
        r["amount"] = round(r["amount"] - a["kg"], 2)
        return {"id": r["id"], "amount_left": r["amount"]}

    def extra_tasks(self): return [(t_pantry_recipe, 2.0)]


def t_pantry_recipe(D, Pl, rng):
    a, b = rng.sample(sorted(D.recs.values(), key=lambda r: r["id"]), 2)
    qa, qb = round(rng.uniform(0.1, 1.5), 1), round(rng.uniform(0.1, 1.5), 1)
    Pl.user(f"I'm cooking: use {qa} kg of {a['name']} and {qb} kg of {b['name']}. Tell me what's left of each.")
    rs = Pl.par([(D, "search", {D.qp: a["name"]}), (D, "search", {D.qp: b["name"]})])
    ha = next(x for x in rs[0]["results"] if x["name"] == a["name"]); hb = next(x for x in rs[1]["results"] if x["name"] == b["name"])
    us = Pl.par([(D, "use", {D.idp: ha["id"], "kg": qa}), (D, "use", {D.idp: hb["id"], "kg": qb})])
    parts, keys = [], []
    for nm, q, u in ((a["name"], qa, us[0]), (b["name"], qb, us[1])):
        if "error" in u: parts.append(f"{nm}: not enough (only {fmt(u['available'])} kg), nothing used"); keys.append(fmt(u["available"]))
        else: parts.append(f"{nm}: {fmt(u['amount_left'])} kg left"); keys.append(fmt(u["amount_left"]))
    Pl.answer("; ".join(parts) + ".", keys=keys)
    return None


# ---------------------------------------------------------------------- 12 garden
class Garden(EntityDomain):
    NAME = "garden"; NOUN, NOUNS, IDP = "plant", "plants", "pl"
    NAMES = ["Cherry Tomato", "Roma Tomato", "Sweet Basil", "Thai Basil", "Lavender", "Rosemary", "Mint", "Sunflower", "Dwarf Lemon", "Snap Pea",
             "Bell Pepper", "Chili Pepper", "Fig Tree"]
    FIELDS = [F("bed", "enum", choices=["north bed", "south bed", "greenhouse", "balcony"], settable=True, filt=True, show=True),
              F("water_every_days", "int", phrase="watering interval", lo=1, hi=14, settable=True, unit=" days"),
              F("last_watered", "date", phrase="last watering date"), F("health", "enum", choices=["thriving", "ok", "wilting"], settable=True, filt=True)]

    def extra_tools(self, vr):
        return [Tool("water", self.pick(["log_watering", "record_watering", "mark_watered"]), "Record that a plant was watered on a date (YYYY-MM-DD).",
                     [P(self.idp, "string", "the plant id"), P("date", "string", "date in YYYY-MM-DD format")], self._water, True)]

    def _water(self, **a):
        import re
        r = self._get(a[self.idp])
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", a["date"]): raise ToolError("date must be YYYY-MM-DD")
        if r["last_watered"] == a["date"]: return {"ok": True, "changed": False, "message": f"already recorded watering on {a['date']}"}
        r["last_watered"] = a["date"]
        return {"ok": True, "changed": True, "id": r["id"], "last_watered": a["date"]}

    def extra_tasks(self): return [(t_garden_water, 1.5)]


def t_garden_water(D, Pl, rng):
    g = rng.choice(D.fld("bed").choices); m, d = rng.randint(1, 12), rng.randint(1, 28)
    ps = [r for r in D.recs.values() if r["bed"] == g]
    if not 1 <= len(ps) <= 4: raise Skip("bed")
    nice = f"{['January','February','March','April','May','June','July','August','September','October','November','December'][m-1]} {d}, 2027"
    Pl.user(f"I watered everything in the {g} on {nice}. Log it for each plant there.")
    r = Pl.call(D, "search", bed=g)
    bad_first = rng.random() < 0.25
    if bad_first:
        e = Pl.call(D, "water", **{D.idp: r["results"][0]["id"], "date": nice})
        assert "error" in e
    Pl.par([(D, "water", {D.idp: x["id"], "date": f"2027-{m:02d}-{d:02d}"}) for x in r["results"]])
    Pl.answer(f"Logged watering on 2027-{m:02d}-{d:02d} for {len(r['results'])} plants in the {g}: " + ", ".join(x["name"] for x in r["results"]) + ".",
              keys=[x["name"] for x in r["results"]])
    return None


# ---------------------------------------------------------------------- 13 IT assets
class Assets(EntityDomain):
    NAME = "assets"; NOUN, NOUNS, IDP = "asset", "assets", "ast"; NAME_PHRASE = "asset tag"
    NAMES = ["Laptop LX-14", "Laptop LX-22", "Monitor 27A", "Monitor 24B", "Dock D3", "Tablet T8", "Headset H2", "Webcam W1", "Laptop PRO-3",
             "Monitor 32C", "Tablet T11", "Keyboard K5"]
    FIELDS = [F("holder", "enum", choices=["unassigned"] + PEOPLE[:6], settable=True, filt=True, show=True),
              F("condition", "enum", choices=["new", "good", "worn", "broken"], settable=True, filt=True),
              F("site", "enum", choices=["HQ", "Annex", "Remote"], filt=True, settable=True, create=True), F("purchase_year", "int", phrase="purchase year", lo=2019, hi=2026)]


# ---------------------------------------------------------------------- 14 music library
class Music(EntityDomain):
    NAME = "music"; NOUN, NOUNS, IDP = "track", "tracks", "trk"; NAME_PHRASE = "title"; CAN_CREATE = False
    NAMES = ["Morning Static", "Paper Moon Drive", "Low Tide", "Neon Orchard", "Glass Rivers", "Slow Comet", "Velvet Hours", "Night Market",
             "Low Orbit", "River Glass", "Morning Comet", "Static Bloom"]
    FIELDS = [F("artist", "text", pool=["The Lanterns", "Mira Vale", "Oak & Ash", "Delta Nine"], show=True),
              F("genre", "enum", choices=["indie", "jazz", "electronic", "folk"], filt=True), F("rating", "int", lo=1, hi=5, settable=True, unit=" stars"),
              F("liked", "bool", settable=True), F("duration_s", "int", phrase="duration in seconds", lo=120, hi=420)]

    def build_extra(self, rng):
        self.state["lists"] = {nm: [] for nm in ["road trip", "focus", "workout", "sunday"]}
        for nm in self.state["lists"]:
            self.state["lists"][nm] = sorted(rng.sample(sorted(self.recs), rng.randint(0, 3)))

    def canon_extra(self, sub): return dict(lists={k: sorted(sub(x) for x in v) for k, v in self.state["lists"].items()})

    def extra_tools(self, vr):
        return [Tool("addpl", self.pick(["add_to_playlist", "playlist_add", "queue_in_playlist"]), "Add a track to a named playlist.",
                     [P(self.idp, "string", "the track id"), P("playlist", "string", "playlist name", enum=sorted(self.state["lists"]))], self._addpl, True),
                Tool("showpl", self.pick(["get_playlist", "playlist_tracks", "show_playlist"]), "List the track ids in a playlist.",
                     [P("playlist", "string", "playlist name", enum=sorted(self.state["lists"]))], self._showpl, False)]

    def _addpl(self, **a):
        r = self._get(a[self.idp]); L = self.state["lists"][a["playlist"]]
        if r["id"] in L: return {"ok": True, "changed": False, "message": f"'{r['name']}' is already in {a['playlist']}"}
        L.append(r["id"]); return {"ok": True, "changed": True, "playlist": a["playlist"], "size": len(L)}

    def _showpl(self, **a): return {"playlist": a["playlist"], "track_ids": list(self.state["lists"][a["playlist"]])}

    def extra_tasks(self): return [(t_music_add, 2.0)]


def t_music_add(D, Pl, rng):
    pl = rng.choice(sorted(D.state["lists"])); ts = rng.sample(sorted(D.recs.values(), key=lambda r: r["id"]), rng.randint(1, 2))
    Pl.user(f"Add {' and '.join(t['name'] for t in ts)} to my {pl} playlist.")
    hits = []
    for t in ts:
        h, _ = _find(D, Pl, t["name"], rng); hits.append(h)
    res = Pl.par([(D, "addpl", {D.idp: h["id"], "playlist": pl}) for h in hits])
    msg = []
    for h, r in zip(hits, res): msg.append(f"{h['name']} was already there" if r.get("changed") is False else f"added {h['name']}")
    Pl.answer(f"{pl}: " + "; ".join(msg) + ".", keys=[h["name"] for h in hits])
    return None


# ---------------------------------------------------------------------- 15 fitness classes
class Classes(EntityDomain):
    NAME = "classes"; NOUN, NOUNS, IDP = "class", "classes", "cls"; CAN_DELETE = False; CAN_CREATE = False
    NAMES = ["Morning Yoga", "Evening Yoga", "Spin 45", "Spin 30", "Core Blast", "Pilates Basics", "Pilates Flow", "Boxing Fit", "Stretch & Relax",
             "Rowing Intervals", "Kettlebell 101"]
    FIELDS = [F("day", "enum", choices=["mon", "tue", "wed", "thu", "fri", "sat"], filt=True, show=True), F("coach", "enum", choices=["Rae", "Tomas", "Ines", "Kofi"], filt=True),
              F("capacity", "int", lo=4, hi=6), F("booked", "int", lo=2, hi=6), F("level", "enum", choices=["beginner", "mixed", "advanced"], settable=True, filt=True)]

    def build_extra(self, rng):
        for r in self.recs.values(): r["booked"] = min(r["booked"], r["capacity"])
        self.state["enrol"] = []

    def canon_extra(self, sub): return dict(enrol=sorted(self.state["enrol"]))

    def extra_tools(self, vr):
        return [Tool("enroll", self.pick(["enroll_member", "book_class_spot", "reserve_spot"]), "Book a member into a class. Fails when the class is full.",
                     [P(self.idp, "string", "the class id"), P("member_id", "string", "member id")], self._enroll, True)]

    def _enroll(self, **a):
        r = self._get(a[self.idp])
        if [r["id"], a["member_id"]] in self.state["enrol"]: return {"ok": True, "changed": False, "message": "member already booked in this class"}
        if r["booked"] >= r["capacity"]: raise ToolError(f"class {r['id']} is full ({r['capacity']}/{r['capacity']})")
        r["booked"] += 1; self.state["enrol"].append([r["id"], a["member_id"]])
        return {"ok": True, "changed": True, "class_id": r["id"], "spots_left": r["capacity"] - r["booked"]}

    def extra_tasks(self): return [(t_class_book, 2.5)]


def t_class_book(D, Pl, rng):
    e = _pick_rec(D, rng); m = f"G{rng.randint(1000, 9999)}"
    Pl.user(f"Book member {m} into {e['name']}. If it's full, try another class with the same coach.")
    hit, _ = _find(D, Pl, e["name"], rng, partial_ok=False)
    r = Pl.call(D, "enroll", **{D.idp: hit["id"], "member_id": m})
    if "error" not in r:
        Pl.answer(f"{m} is booked into {e['name']} ({r['spots_left']} spots left).", keys=[e["name"]]); return None
    g = Pl.call(D, "get", **{D.idp: hit["id"]})["class"]
    s = Pl.call(D, "search", coach=g["coach"])
    for x in s["results"]:
        if x["id"] == hit["id"]: continue
        r2 = Pl.call(D, "enroll", **{D.idp: x["id"], "member_id": m})
        if "error" not in r2:
            Pl.answer(f"{e['name']} is full, so I booked {m} into {x['name']} ({x['day']}) with {g['coach']} instead.", keys=[x["name"]]); return None
        if Pl.n_calls >= 7: break
    Pl.answer(f"{e['name']} is full and no other class with {g['coach']} has space, so {m} is not booked.", keys=[g["coach"]])
    return None


# ---------------------------------------------------------------------- 16 mailbox (folders)
class Mailbox(EntityDomain):
    NAME = "mailbox"; NOUN, NOUNS, IDP = "email", "emails", "em"; NAME_PHRASE = "subject"; CAN_CREATE = False
    NAMES = ["Invoice March", "Invoice April", "Team offsite", "Lease renewal", "Flight receipt", "Dentist reminder", "Newsletter weekly",
             "Password changed", "Quarterly report", "Offsite agenda", "Receipt hardware", "Lease questions"]
    FIELDS = [F("folder", "enum", choices=["inbox", "archive", "receipts", "work"], filt=True, show=True),
              F("unread", "bool", settable=True, filt=True), F("sender", "text", pool=["billing@arbor.test", "hr@kestrel.test", "noreply@rail.test", "ana@pine.test"]),
              F("starred", "bool", settable=True)]

    def build_extra(self, rng): self.state["folders"] = ["inbox", "archive", "receipts", "work"]

    def canon_extra(self, sub): return dict(folders=sorted(self.state["folders"]))

    def extra_tools(self, vr):
        return [Tool("mkfolder", self.pick(["create_folder", "new_mail_folder", "add_folder"]), "Create a mail folder.",
                     [P("folder", "string", "folder name")], self._mkfolder, True),
                Tool("move", self.pick(["move_email", "file_email", "move_to_folder"]), "Move an email to an existing folder.",
                     [P(self.idp, "string", "the email id"), P("folder", "string", "destination folder")], self._move, True)]

    def _mkfolder(self, **a):
        if a["folder"] in self.state["folders"]: return {"ok": True, "changed": False, "message": f"folder '{a['folder']}' already exists"}
        self.state["folders"].append(a["folder"]); return {"ok": True, "changed": True, "folder": a["folder"]}

    def _move(self, **a):
        r = self._get(a[self.idp])
        if a["folder"] not in self.state["folders"]: raise ToolError(f"folder '{a['folder']}' does not exist")
        if r["folder"] == a["folder"]: return {"ok": True, "changed": False, "message": f"already in {a['folder']}"}
        r["folder"] = a["folder"]; return {"ok": True, "changed": True, "id": r["id"], "folder": a["folder"]}

    def extra_tasks(self): return [(t_mail_file, 2.5)]


def t_mail_file(D, Pl, rng):
    e = _pick_rec(D, rng); fol = rng.choice(["receipts", "archive", "taxes", "travel", "later", "work"])
    Pl.user(_say(rng, ["File the email \"{s}\" into the {f} folder (create the folder if needed).", "Move \"{s}\" to {f}."], s=e["name"], f=fol))
    hit, _ = _find(D, Pl, e["name"], rng)
    r = Pl.call(D, "move", **{D.idp: hit["id"], "folder": fol})
    if "error" in r:
        Pl.call(D, "mkfolder", folder=fol)
        r = Pl.call(D, "move", **{D.idp: hit["id"], "folder": fol})
        Pl.answer(f"The folder {fol} didn't exist, so I created it and moved \"{e['name']}\" there.", keys=[fol])
    elif r.get("changed") is False:
        Pl.answer(f"\"{e['name']}\" is already in {fol}.", keys=[fol])
    else:
        Pl.answer(f"Moved \"{e['name']}\" to {fol}.", keys=[fol])
    return dict(id=hit["id"], name=e["name"], known={"folder": fol})


ENTITY_DOMAINS = [Home, Stock, Notebook, Board, Library, Issues, Contacts, Samples, Expenses, Accounts, Pantry, Garden, Assets, Music, Classes, Mailbox]
