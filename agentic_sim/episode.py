"""RL / eval episode generator: seed -> (record with the scripted solution, task spec). Pure Python, deterministic in the seed.

episode = 1-3 user turns on one primary domain, plus 0-3 distractor domains whose tools are also listed (order shuffled half the time).
Turn 1 is a task template. Later turns are follow-ups on the same entity (entity domains: "set its X", "what was its X again" = answer from context without a
call, "and its Y?", "delete it") or a fresh task on the carried state. Episodes with fewer than 2 or more than 8 tool calls are re-drawn.

spec (RL / eval) = dict(id, domains=[[NAME, seed, variant], ...], tools (JSON schemas, exposed names), users [user text per turn],
goals [{keys, kind}], target (canonical JSON of the final state), mutates (target != initial), n_calls, n_steps, tier)
"""
import random
from .core import Sim, canon_json, h64
from .planner import Planner
from .entity import Skip, EntityDomain, FOLLOW
from .domains_entity import ENTITY_DOMAINS
from .bespoke import BESPOKE_DOMAINS

DOMAINS = ENTITY_DOMAINS + BESPOKE_DOMAINS
BY_NAME = {d.NAME: d for d in DOMAINS}
MIN_CALLS, MAX_CALLS = 2, 8


def tier_of(n_calls): return 1 if n_calls <= 2 else 2 if n_calls <= 4 else 3


def build_sim(doms):
    """doms = [[NAME, seed, variant], ...] -> Sim (fresh, deterministic)."""
    return Sim([BY_NAME[n](s, v) for n, s, v in doms])


def _wpick(rng, items):
    fs, ws = zip(*items)
    return rng.choices(fs, weights=ws)[0]


def _try(seed, k, domain=None, tier=None):
    rng = random.Random(h64(f"ep|{seed}|{k}"))
    D0 = BY_NAME[domain] if domain else rng.choice(DOMAINS)
    doms = [[D0.NAME, rng.randrange(1 << 30), rng.randrange(1 << 20)]]
    n_dis = rng.choices([0, 1, 2, 3], weights=[0.25, 0.4, 0.25, 0.1])[0]   # distractor domains: longer, BFCL-like tool lists
    for D1 in rng.sample([d for d in DOMAINS if d is not D0], n_dis): doms.append([D1.NAME, rng.randrange(1 << 30), rng.randrange(1 << 20)])
    rng.shuffle(doms) if rng.random() < 0.5 else None
    doms.sort(key=lambda d: d[0] != D0.NAME) if rng.random() < 0.5 else None
    sim = build_sim(doms); D = next(d for d in sim.domains if d.NAME == D0.NAME)
    init = canon_json(sim.canon())
    Pl = Planner(sim, rng)
    n_turns = rng.choices([1, 2, 3], weights=[0.5, 0.33, 0.17])[0] if tier is None or tier > 1 else 1
    focus = _wpick(rng, D.tasks())(D, Pl, rng)
    for _ in range(n_turns - 1):
        if isinstance(D, EntityDomain) and focus and rng.random() < 0.65:
            focus = _wpick(rng, FOLLOW)(D, Pl, rng, focus)
        else:
            focus = _wpick(rng, D.tasks())(D, Pl, rng)
    if not (MIN_CALLS <= Pl.n_calls <= MAX_CALLS): raise Skip(f"calls {Pl.n_calls}")
    if tier is not None and tier_of(Pl.n_calls) != tier: raise Skip("tier")
    target = canon_json(sim.canon())
    return dict(sim=sim, doms=doms, Pl=Pl, target=target, mutates=target != init, prim=D0.NAME)


def make_episode(seed, domain=None, tier=None, max_tries=40):
    """-> dict(record, spec) or None."""
    for k in range(max_tries):
        try: r = _try(seed, k, domain, tier)
        except Exception: continue          # Skip / assertion / template edge case -> redraw
        sim, Pl = r["sim"], r["Pl"]
        eid = f"asim{seed}"
        tools = sim.tool_schemas()
        prim = r["prim"]
        record = dict(src="agentic_sim", id=eid, sub=prim, sys="", tools=tools, turns=Pl.turns, gen="scripted", lic="own")
        spec = dict(id=eid, domains=r["doms"], tools=tools, users=[g["user"] for g in Pl.goals],
                    goals=[dict(keys=g["keys"], kind=g["kind"], calls=g["calls"], ok=g["ok"], copied=g["copied"]) for g in Pl.goals],
                    target=r["target"], mutates=r["mutates"], n_calls=Pl.n_calls, n_steps=Pl.n_steps, n_errors=Pl.n_errors, n_nochange=Pl.n_nochange,
                    tier=tier_of(Pl.n_calls), domain=prim)
        return dict(record=record, spec=spec)
    return None
