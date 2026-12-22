"""SFT episode generator: seed -> (record, meta). Pure Python, deterministic in the seed and the pinned second-question choice.

  kind      share  what
  tool       48%   the task templates of episode.py, 1 to 10 calls, 0 to 7 distractor domains. Part of them carry one masked own-mistake
                   step (wrong or missing parameter -> error -> corrected call) or a no-call turn after a tool turn.
  util       20%   a question whose fitting utility tool (utility.py) is listed -> it must be called. 30% of the turns ask two questions at
                   once -> two calls in one step.
  sigfix     14%   entity domains with non-obvious id / search parameter names. rename: the obvious name -> unexpected-argument error -> the
                   call with the listed name. drop: an extra argument -> error -> the same call without it. othertool: get-by-id with a name,
                   or an unlisted function -> error -> the listed search tool. clean: the first call already reads the schema.
  nocall     10%   the same question kinds as util, but no listed tool fits -> answered directly. Also greetings, "what can you do" and
                   out-of-scope actions.
  nofit       4%   a request on the primary domain that no listed tool supports -> say so.
  askparam    4%   a required value is missing -> ask for it, the user supplies it, then the calls.

One question generator (gen_q) feeds util and nocall, so the phrasing does not give away whether a call is needed. Long tool
lists, plain-text error results and irrelevant-tool cases have the shapes that small models fail on in BFCL. The tools, states, requests
and answers are our own. No BFCL or tau-bench API, text or data is used.
"""
import math, random
from .core import Sim, canon_json, h64
from .entity import Skip, EntityDomain, FOLLOW, _say
from .episode import DOMAINS as BASE_DOMAINS, BY_NAME as BASE_BY_NAME, _wpick, tier_of
from .utility import UTIL_DOMAINS, UNIT_CODES, DAYS
from .sft_turns import (SftPlanner, nofit_turn, askparam_turns, services, CHAT, OOS, TH_DIRECT, TH_NOFIT, WORDS, UNITS, BLURB_FMT, N_DIS_W, ERR_STYLES,
                        ODD_ID, ODD_Q, SERVICE, SVC_TITLE, _num)

KINDS = [("tool", 0.48), ("util", 0.20), ("sigfix", 0.14), ("nocall", 0.10), ("nofit", 0.04), ("askparam", 0.04)]
P_FAULT, P_INSERT = 0.15, 0.15
MIN_CALLS, MAX_CALLS = 1, 10
SIG_MODES = [("rename", 0.40), ("drop", 0.15), ("othertool", 0.15), ("clean", 0.30)]
ERR_UNIFORM = [("json", 0.25), ("exec", 0.25), ("plain", 0.25), ("pytype", 0.25)]
ALL_DOMAINS = BASE_DOMAINS + UTIL_DOMAINS
BY_NAME = {**BASE_BY_NAME, **{d.NAME: d for d in UTIL_DOMAINS}}
ENT = [d for d in BASE_DOMAINS if issubclass(d, EntityDomain)]


# ------------------------------------------------------------------------------------------------ sims with odd parameter names
class _Odd:
    def pick(self, opts):
        n = self.NOUN.replace(" ", "_"); o = list(opts)
        if o == [f"{n}_id", "id"]: return self.ODD_ID
        if o == ["query", "name", "keyword", "search_text"]: return self.ODD_Q
        return super().pick(opts)


_ODD_CACHE = {}


def odd_class(C, idn, qn):
    k = (C, idn, qn)
    if k not in _ODD_CACHE: _ODD_CACHE[k] = type("Odd" + C.__name__, (_Odd, C), dict(ODD_ID=idn, ODD_Q=qn))
    return _ODD_CACHE[k]


def build_sft_sim(doms):
    """doms = [[NAME, seed, variant] or [NAME, seed, variant, odd_id, odd_q], ...] -> Sim."""
    out = []
    for d in doms:
        C = BY_NAME[d[0]]
        if len(d) > 3: C = odd_class(C, d[3], d[4])
        out.append(C(d[1], d[2]))
    return Sim(out)


# ------------------------------------------------------------------------------------------------ shared question generators
def gen_q(kind, rng):
    """-> dict(q, dom, key, args (canonical), direct (value), ans(value) -> answer text). dom None = no tool can answer it."""
    if kind == "mul":
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        q = _say(rng, ["What is {a} times {b}?", "Quick one: {a} x {b}?", "Can you multiply {a} by {b} for me?", "What do you get when you multiply {a} and {b}?"], a=a, b=b)
        return dict(q=q, dom="calc", key="arith", args=dict(op="multiply", x=a, y=b), direct=a * b, ans=lambda v: f"{a} × {b} = {_num(v)}.")
    if kind == "add":
        a, b = rng.randint(100, 9999), rng.randint(100, 9999)
        q = _say(rng, ["What's {a} plus {b}?", "Add {a} and {b}.", "What do {a} and {b} add up to?"], a=a, b=b)
        return dict(q=q, dom="calc", key="arith", args=dict(op="add", x=a, y=b), direct=a + b, ans=lambda v: f"{a:,} + {b:,} = {_num(v)}.")
    if kind == "sub":
        a, b = rng.randint(500, 9999), rng.randint(10, 499)
        q = _say(rng, ["What is {a} minus {b}?", "Subtract {b} from {a}.", "How much is {a} take away {b}?"], a=a, b=b)
        return dict(q=q, dom="calc", key="arith", args=dict(op="subtract", x=a, y=b), direct=a - b, ans=lambda v: f"{a:,} − {b:,} = {_num(v)}.")
    if kind == "div":
        a, b = rng.randint(100, 999), rng.randint(3, 12)
        q = _say(rng, ["What is {a} divided by {b}?", "Divide {a} by {b}, please."], a=a, b=b)
        return dict(q=q, dom="calc", key="arith", args=dict(op="divide", x=a, y=b), direct=a / b, ans=lambda v: f"{a} ÷ {b} ≈ {_num(round(v, 2))}.")
    if kind == "pct":
        p, x = rng.choice([5, 10, 12, 15, 18, 20, 25, 30, 40, 75]), rng.randint(20, 900)
        q = _say(rng, ["What is {p}% of {x}?", "How much is {p} percent of {x}?", "Take {p}% of {x}."], p=p, x=x)
        return dict(q=q, dom="calc", key="pct", args=dict(percent=p, value=x), direct=p * x / 100, ans=lambda v: f"{p}% of {x} is {_num(round(v, 2))}.")
    if kind == "gcd":
        g = rng.randint(2, 15); a, b = g * rng.randint(2, 12), g * rng.randint(2, 12)
        if a == b: b += g
        q = _say(rng, ["What's the GCD of {a} and {b}?", "Which is the largest whole number that divides both {a} and {b}?", "Greatest common divisor of {a} and {b}, please."], a=a, b=b)
        return dict(q=q, dom="calc", key="gcd", args=dict(n1=a, n2=b), direct=math.gcd(a, b), ans=lambda v: f"GCD({a}, {b}) = {v}.")
    if kind in ("circ_a", "circ_c"):
        r = rng.randint(1, 30); u = rng.choice(["cm", "m", "mm"]); qa = kind == "circ_a"
        q = (_say(rng, ["A circle has radius {r} {u}. How big is its area?", "Area of a circle whose radius is {r} {u}?", "How much area does a circle with radius {r} {u} cover?"], r=r, u=u) if qa else
             _say(rng, ["A circle has radius {r} {u}. How long is its circumference?", "Circumference for a radius of {r} {u}?", "How far around is a circle with radius {r} {u}?"], r=r, u=u))
        d = math.pi * r * r if qa else 2 * math.pi * r
        return dict(q=q, dom="calc", key="circle", args=dict(radius=r, quantity="area" if qa else "circumference"), direct=d,
                    ans=lambda v: f"The {'area' if qa else 'circumference'} is about {_num(round(v, 2))} {u}{'²' if qa else ''}.")
    if kind == "sortn":
        vs = rng.sample(range(1, 200), rng.randint(4, 6)); desc = rng.random() < 0.4
        q = _say(rng, ["Order {l} from largest to smallest.", "Sort {l} in descending order."] if desc else ["Sort these numbers from smallest to largest: {l}.", "Put {l} in ascending order."],
                 l=", ".join(map(str, vs)))
        return dict(q=q, dom="calc", key="sort", args=dict(values=vs, descending=desc) if desc else dict(values=vs), direct=sorted(vs, reverse=desc),
                    ans=lambda v: ", ".join(map(str, v)) + ".")
    if kind == "conv":
        a, b, f = rng.choice(UNITS); x = rng.randint(2, 250)
        q = _say(rng, ["How many {b} is {x} {a}?", "Convert {x} {a} to {b}.", "{x} {a} in {b}?"], a=a, b=b, x=x)
        return dict(q=q, dom="units", key="convert", args=dict(value=x, src=UNIT_CODES[a], dst=UNIT_CODES[b]), direct=x * f,
                    ans=lambda v: f"{x} {a} is about {_num(round(v, 2))} {b}.")
    if kind == "temp":
        c = rng.randint(-10, 40)
        q = _say(rng, ["What is {c} degrees Celsius in Fahrenheit?", "Convert {c}°C to Fahrenheit."], c=c)
        return dict(q=q, dom="units", key="convert", args=dict(value=c, src="C", dst="F"), direct=c * 9 / 5 + 32, ans=lambda v: f"{c}°C is {_num(round(v, 1))}°F.")
    if kind == "letters":
        w = rng.choice(WORDS)
        return dict(q=_say(rng, ["How many letters are in the word '{w}'?", "Count the letters in '{w}'."], w=w), dom="textkit", key="letters", args=dict(text=w),
                    direct=len(w), ans=lambda v: f"'{w}' has {v} letters.")
    if kind == "reverse":
        w = rng.choice(WORDS)
        return dict(q=_say(rng, ["Spell '{w}' backwards.", "What is '{w}' reversed?"], w=w), dom="textkit", key="reverse", args=dict(text=w), direct=w[::-1],
                    ans=lambda v: f"'{w}' backwards is '{v}'.")
    if kind == "sortw":
        ws = rng.sample(WORDS, rng.randint(3, 5))
        return dict(q=_say(rng, ["Put these words in alphabetical order: {l}.", "Sort alphabetically: {l}."], l=", ".join(ws)), dom="textkit", key="sortw",
                    args=dict(words=ws), direct=sorted(ws), ans=lambda v: ", ".join(v) + ".")
    if kind == "weekday":
        i, n = rng.randrange(7), rng.randint(1, 12)
        return dict(q=_say(rng, ["What day of the week is {n} days after {d}?", "If today is {d}, what day is it in {n} days?"], d=DAYS[i], n=n), dom="textkit",
                    key="weekday", args=dict(day=DAYS[i], days=n), direct=DAYS[(i + n) % 7], ans=lambda v: f"{v}.")
    if kind == "seq":
        a, d = rng.randint(1, 20), rng.randint(2, 9); seq = [a + i * d for i in range(4)]
        return dict(q=_say(rng, ["What comes next in this sequence: {s}, ...?", "Next number after {s}?"], s=", ".join(map(str, seq))), dom=None, direct=a + 4 * d,
                    ans=lambda v: f"{v} (each step adds {d}).")
    a, b = rng.sample(range(10, 999), 2)
    return dict(q=_say(rng, ["Which is larger, {a} or {b}?", "Is {a} bigger than {b}?"], a=a, b=b), dom=None, direct=max(a, b), ans=lambda v: f"{v} is larger.")


QKINDS = {"calc": ["mul", "add", "sub", "div", "pct", "gcd", "circ_a", "circ_c", "sortn"], "units": ["conv", "conv", "temp"],
          "textkit": ["letters", "reverse", "sortw", "weekday"], None: ["seq", "larger"]}


def nocall_turn(Pl, rng, sim, listed):
    """a turn answered without any call. Computable questions only when NO listed domain fits them (contrast with util episodes)."""
    names = {d.NAME for d in sim.domains}
    qk = QKINDS[None] + [k for dom in ("calc", "units", "textkit") if dom not in listed for k in QKINDS[dom]]
    oos = [o for o in OOS if not (o[2] & names)]
    k = rng.choices(["q", "chat", "help", "oos"], weights=[6, 1.5, 0.8, 2.5 if oos else 0])[0]
    if k == "q":
        g = gen_q(rng.choice(qk), rng); Pl.user(g["q"], kind="nocall"); Pl.direct(g["ans"](g["direct"]), rng.choice(TH_DIRECT)); return
    if k == "chat":
        qs, As = rng.choice(CHAT); Pl.user(rng.choice(qs), kind="nocall"); Pl.direct(rng.choice(As), rng.choice(TH_DIRECT)); return
    if k == "help":
        Pl.user(rng.choice(["What can you help me with?", "What are you able to do here?", "Which tasks can you handle?"]), kind="nocall")
        Pl.direct(_say(rng, ["I can work with {s} using the available tools.", "With the tools I have, I can manage {s}."], s=services(sim)), rng.choice(TH_DIRECT)); return
    qs, cap, _ = rng.choice(oos); Pl.user(rng.choice(qs), kind="oos")
    Pl.direct(_say(rng, ["None of the available tools can {c}. I can help with {s}.", "I can't {c} with the tools I have here; they cover {s}."], c=cap, s=services(sim)),
              rng.choice(TH_NOFIT), kind="oos")


def util_turn(Pl, rng, sim, dom_name):
    """a computable question whose fitting utility tool is listed -> call it (30%: two questions -> two calls in one step) -> answer."""
    gs = [gen_q(rng.choice(QKINDS[dom_name]), rng)]
    listed_util = [d.NAME for d in sim.domains if d.NAME in QKINDS]
    if rng.random() < 0.3: gs.append(gen_q(rng.choice(QKINDS[rng.choice(listed_util)]), rng))
    q = gs[0]["q"] if len(gs) == 1 else gs[0]["q"].rstrip("?.") + _say(rng, ["? Also, {b}", ", and {b}", ". Then: {b}"], b=gs[1]["q"][0].lower() + gs[1]["q"][1:])
    Pl.user(q)
    D = {d.NAME: d for d in sim.domains}
    rs = Pl.par([(D[g["dom"]], g["key"], D[g["dom"]].args(g["key"], **g["args"])) for g in gs])
    outs = []
    for g, r in zip(gs, rs):
        if "error" in r: raise Skip("util error")
        v = r.get("result", r.get("value", r.get("sorted", r.get("letters", r.get("reversed", r.get("day"))))))
        outs.append(g["ans"](v))
    Pl.answer(" ".join(outs), keys=[])


# ------------------------------------------------------------------------------------------------ episode
def _try(seed, k, run_seed, second=None):
    rng = random.Random(h64(f"{run_seed}|{seed}|{k}"))
    kind = _wpick(rng, KINDS)
    D0 = rng.choice(UTIL_DOMAINS if kind == "util" else ENT if kind in ("nofit", "askparam", "sigfix") else BASE_DOMAINS)
    prim = [D0.NAME, rng.randrange(1 << 30), rng.randrange(1 << 20)]
    if kind == "sigfix": prim += [rng.choice(ODD_ID), rng.choice(ODD_Q)]
    doms = [prim]
    n_dis = rng.choices(range(len(N_DIS_W)), weights=N_DIS_W)[0]
    for D1 in rng.sample([d for d in ALL_DOMAINS if d is not D0], n_dis): doms.append([D1.NAME, rng.randrange(1 << 30), rng.randrange(1 << 20)])
    rng.shuffle(doms) if rng.random() < 0.5 else None
    doms.sort(key=lambda d: d[0] != D0.NAME) if rng.random() < 0.5 else None
    sim = build_sft_sim(doms); D = next(d for d in sim.domains if d.NAME == D0.NAME)
    listed = {d.NAME for d in sim.domains}
    sig_mode = _wpick(rng, SIG_MODES) if kind == "sigfix" else None
    err_style = _wpick(rng, ERR_UNIFORM if kind == "sigfix" else ERR_STYLES)
    Pl = SftPlanner(sim, rng, err_style=err_style, fault=kind == "tool" and rng.random() < P_FAULT, cls_prefix=rng.random() < 0.5, D=D, sig_mode=sig_mode)
    init = canon_json(sim.canon())
    if kind == "nocall":
        for _ in range(rng.choices([1, 2], weights=[0.7, 0.3])[0]): nocall_turn(Pl, rng, sim, listed)
    elif kind == "nofit":
        nofit_turn(D, Pl, rng, sim)
        if rng.random() < 0.5: _wpick(rng, D.tasks())(D, Pl, rng)
    elif kind == "askparam":
        focus = askparam_turns(D, Pl, rng)
        if rng.random() < 0.3 and focus: _wpick(rng, FOLLOW)(D, Pl, rng, focus)
    elif kind == "util":
        n_turns = rng.choices([1, 2], weights=[0.65, 0.35])[0]
        util_turn(Pl, rng, sim, D.NAME)
        if n_turns == 2:
            if rng.random() < 0.5:
                pick = rng.choice(sorted(n for n in listed if n in QKINDS)); util_turn(Pl, rng, sim, second or pick)
            else: nocall_turn(Pl, rng, sim, listed)     # contrast inside one episode: a listed calculator does not make a text question a call
    else:   # tool / sigfix: the task templates of episode.py on the primary domain
        n_turns = rng.choices([1, 2, 3], weights=[0.5, 0.33, 0.17])[0]
        ins = rng.randrange(1, n_turns + 1) if (kind == "tool" and rng.random() < P_INSERT) else -1
        focus = None
        for t in range(n_turns):
            if t == ins: nocall_turn(Pl, rng, sim, listed)
            if t > 0 and isinstance(D, EntityDomain) and focus and rng.random() < 0.65: focus = _wpick(rng, FOLLOW)(D, Pl, rng, focus)
            else: focus = _wpick(rng, D.tasks())(D, Pl, rng)
        if ins == n_turns: nocall_turn(Pl, rng, sim, listed)
        if kind == "sigfix" and sig_mode != "clean" and not Pl.n_sig: raise Skip("sig not placed")
    if Pl.n_calls > MAX_CALLS or (kind in ("tool", "util", "sigfix") and Pl.n_calls < MIN_CALLS): raise Skip(f"calls {Pl.n_calls}")
    tools = sim.tool_schemas()
    if rng.random() < 0.5:
        owner = {t.name: d.NAME for d in sim.domains for t in d.tools}; bf = rng.choice(BLURB_FMT)
        tools = [dict(t, description=bf.format(T=SVC_TITLE[owner[t["name"]]], s=SERVICE[owner[t["name"]]], d=t["description"])) for t in tools]
    if kind == "nocall" and rng.random() < 0.3:
        # a handful of tools, never one that fits a computable question asked here (fit filter already used `listed`)
        tools = rng.sample(tools, min(len(tools), rng.randint(1, 4)))
    if kind == "util" and rng.random() < 0.3:   # just the primary utility's tools (+ maybe one other domain)
        keep = {t.name for t in D.tools} | ({t.name for t in rng.choice(sim.domains).tools} if rng.random() < 0.5 else set())
        used = {c["name"] for t in Pl.turns if t["role"] == "assistant" for c in t.get("calls") or []}
        keep |= used
        tools = [t for t in tools if t["name"] in keep]
    return dict(Pl=Pl, doms=doms, tools=tools, kind=kind, prim=D0.NAME, err_style=err_style, sig_mode=sig_mode, mutates=canon_json(sim.canon()) != init)


def make_sft_episode(seed, run_seed, id_prefix, second=None, max_tries=60):
    """-> dict(record, meta, users) or None. run_seed, id_prefix: text from recipe.json that goes into the random draws and the record id.
    second = utility domain of the second question of a two-turn util episode, instead of the seeded choice (second_util.json in
    data/stages/05_agentic_sim/README.md)."""
    for k in range(max_tries):
        try: r = _try(seed, k, run_seed, second)
        except Exception: continue
        Pl = r["Pl"]
        rec = dict(src="agentic_sim", id=f"{id_prefix}{seed}", sub=r["prim"], sys="", tools=r["tools"], turns=Pl.turns, gen="scripted", lic="own")
        meta = dict(domain=r["prim"], kind=r["kind"], tier=tier_of(max(Pl.n_calls, 1)), n_calls=Pl.n_calls, n_steps=Pl.n_steps, n_errors=Pl.n_errors,
                    n_nochange=Pl.n_nochange, n_faults=Pl.n_faults + Pl.n_sig, sig_mode=r["sig_mode"], mutates=r["mutates"], err_style=r["err_style"],
                    cls_prefix=Pl.cls_prefix, n_tools=len(r["tools"]), n_user=sum(t["role"] == "user" for t in Pl.turns),
                    n_nocall_turns=sum(g["kind"] in ("nocall", "oos", "nofit") for g in Pl.goals), doms=r["doms"],
                    parallel_steps=sum(1 for t in Pl.turns if t["role"] == "assistant" and len(t.get("calls") or []) > 1))
        return dict(record=rec, meta=meta, users=[g["user"] for g in Pl.goals])
    return None
