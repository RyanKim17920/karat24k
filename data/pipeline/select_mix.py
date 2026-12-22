#!/usr/bin/env python
"""Pool step 4: choose the docs of a stage -> an explicit, tokenizer-independent PLAN (plans/<stage>.npz + .json).

  python select_mix.py pretrain|midtrain|pretrain_release|midtrain_release
Per source: candidate docs = pool docs not removed by decontam (contam/<pool>/remove.npz, plus contam/<stage>_extra.npz = docs removed by
`decon.py final` on an assembled selection, see fix_extra.py), filled in ascending RANK order (= the source's read order: files that the base
build and its extension already used come first) until the source's quota (share x total) is reached.
units: "gpt2" (first selection: shares of GPT-2 tokens) or "tok32k" (final selection: shares of 32k-tokenizer tokens; GPT-2 quota = share x total / ratio_s with
ratio_s = 32k/GPT-2 tokens of source s measured on the first assembly).
per_tag sources (code): each language gets quota x (its available tokens / all available tokens of the source), keeping the pool's language mix.
Groups: a non-filler source that cannot fill its quota passes the shortfall to its group's FILLER ("*"). If a filler still cannot fill, the
TOTAL is lowered until every quota fits (no repetition anywhere); reported in the plan json.
Streams: "main" = the stage's pool; "replay" = pretrain-pool docs not in a pretrain plan (midtrain web replay); further named extra pools
(final selection: "code_extra" extra Stack-v2-edu pool, "mc" letter-MC pool). Group keys are "<stream>:<source>" (no prefix = main).
Selected docs keep their pool order (uniform random); streams are interleaved by a seeded uniform permutation of stream labels.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

SEL, SEL_MT = RECIPE["select_pretrain"], RECIPE["select_midtrain"]
PT_SHARES, MT_GROUPS = SEL["shares"], SEL_MT["groups"]
STAGES = {
    "pretrain": dict(total=SEL["total"], groups={s: {s + "*": v} for s, v in PT_SHARES.items()}, per_tag={"stackv2"},
                     val=[f"{EXT_BUILD}/pretrain/val.bin"], seed=SEL["seed"]),
    "midtrain": dict(total=SEL_MT["total"], groups=MT_GROUPS, per_tag={"d_fim"}, val=[f"{EXT_BUILD}/midtrain/val.bin"], seed=SEL_MT["seed"],
                     replay_pool="pretrain", replay_exclude="pretrain"),
}


def release_stages():
    """Final selection: shares in 32k-tokenizer units, starting from the first assembly's actual 32k shares."""
    RPT, RMT = RECIPE["select_pretrain_release"], RECIPE["select_midtrain_release"]; mc = RMT["letter_mc_share"]
    X = {s: json.load(open(f"{GOLDEN_DATA}/first_selection/{s}/mix.json")) for s in ("pretrain", "midtrain")}
    # pretrain_release: code 14% (32k), extra taken from DCLM + FinePhrase proportionally, every other 32k share unchanged; total = first 32k total
    sp = {k: v["share"] for k, v in X["pretrain"]["per_source"].items()}; rp = {k: v["tokens"] / v["gpt2_tokens"] for k, v in X["pretrain"]["per_source"].items()}
    need = RPT["code_share"] - sp["stackv2"]; df = sp["dclm"] + sp["finephrase"]
    sh = dict(sp, stackv2=RPT["code_share"], dclm=sp["dclm"] * (df - need) / df, finephrase=sp["finephrase"] * (df - need) / df)
    g = {s: {s + "*": v} for s, v in sh.items() if s != "stackv2"}
    g["code"] = {"code_extra:stackv2*": 0.0, "stackv2": sh["stackv2"]}   # first code pool first (all of it), the new pool fills the rest
    rat = dict(rp); rat["code_extra:stackv2"] = rp["stackv2"]
    pt = dict(total=X["pretrain"]["train_tokens"], units="tok32k", ratio=rat, groups=g, per_tag={"stackv2"}, val=[f"{EXT_BUILD}/pretrain/val.bin"], seed=RPT["seed"],
              pool="pretrain", extra_pools={"code_extra": "pretrain_code_extra"})
    # midtrain_release: 32k shares of the first assembly (same groups/fillers) + letter-MC 4%, taken from synth_gen + finephrase_mt proportionally
    sm = {k: v["share"] for k, v in X["midtrain"]["per_source"].items()}; rm = {k: v["tokens"] / v["gpt2_tokens"] for k, v in X["midtrain"]["per_source"].items()}
    a, b = sm["synth_gen"], sm["finephrase_mt"]; sm["synth_gen"] = a - mc * a / (a + b); sm["finephrase_mt"] = b - mc * b / (a + b)
    G = {}
    for gn, d in MT_GROUPS.items():
        G[gn] = {k: sm[k.rstrip("*").replace("replay:", "replay_")] for k in d}
    G["letter_mc"] = RMT["letter_mc"]
    rat = {k.replace("replay_", "replay:"): v for k, v in rm.items()}; rat.update(RMT["letter_mc_tokens_per_gpt2_token"])   # MC ratio: estimate; actual reported
    mt = dict(total=X["midtrain"]["train_tokens"], units="tok32k", ratio=rat, groups=G, per_tag={"d_fim"}, val=[f"{EXT_BUILD}/midtrain/val.bin"], seed=RMT["seed"],
              pool="midtrain", replay_pool="pretrain", replay_exclude="pretrain_release", extra_pools={"mc": "midtrain_mc"}, inherit_extra=["midtrain"],
              exclude_hash_plan="pretrain_release")
    return {"pretrain_release": pt, "midtrain_release": mt}


def load_pool(name, stages=()):
    R = f"{POOLS}/{name}"; I = dict(np.load(f"{R}/index.npz")); J = json.load(open(f"{R}/merge.json"))
    rm = np.zeros(len(I["h"]), bool); rp = f"{POOL_BUILD}/contam/{name}/remove.npz"
    if not os.path.exists(rp): raise SystemExit(f"pool {name} is not decontaminated, missing {rp}: run decon.py pool {name} first")
    rm[np.load(rp)["doc"]] = True
    for st in stages:   # docs removed by decon on an ASSEMBLED selection of <st> (fix_extra.py), as pool doc ids
        xp = f"{POOL_BUILD}/contam/{st}_extra.npz"
        if os.path.exists(xp) and name in np.load(xp): rm[np.load(xp)[name]] = True
    return I, J, rm


def plan_hashes(stage):
    P = np.load(f"{POOL_BUILD}/plans/{stage}.npz"); PJ = json.load(open(f"{POOL_BUILD}/plans/{stage}.json"))
    return np.unique(np.concatenate([np.load(f"{POOLS}/{p}/index.npz")["h"][P["doc"][P["stream"] == i]] for i, p in enumerate(PJ["streams"])]))


def fill(cand, rank, ntok, quota):
    if quota <= 0 or len(cand) == 0: return cand[:0]
    o = cand[np.argsort(rank[cand], kind="stable")]; cs = np.cumsum(ntok[o].astype(np.int64))
    k = int(np.searchsorted(cs, quota)); return o[:min(k + 1, len(o))]


def main(stage):
    C = STAGES.get(stage) or release_stages()[stage]; t0 = time.time(); inherited = C.get("inherit_extra", []); xs = [stage] + inherited
    for s in inherited:
        if not os.path.exists(f"{POOL_BUILD}/contam/{s}_extra.npz"): raise SystemExit(f"missing {POOL_BUILD}/contam/{s}_extra.npz: run fix_extra.py {s} first")
    pools = {"main": C.get("pool", stage)}
    if C.get("replay_pool"): pools["replay"] = C["replay_pool"]
    pools.update(C.get("extra_pools", {}))
    streams = {}
    for sk, pn in pools.items():
        I, J, rm = load_pool(pn, xs)
        if sk == "replay":   # never repeat a doc of the pretrain plan
            P0 = np.load(f"{POOL_BUILD}/plans/{C['replay_exclude']}.npz"); PJ0 = json.load(open(f"{POOL_BUILD}/plans/{C['replay_exclude']}.json"))
            i0 = PJ0["streams"].index(pn); used = np.zeros(len(I["h"]), bool); used[P0["doc"][P0["stream"] == i0]] = True; rm = rm | used
        if C.get("exclude_hash_plan"):   # and no doc byte-identical to a pretrain-plan doc (e.g. Stack-Edu FIM non-FIM docs == Stack-v2 docs)
            dup = in_sorted(I["h"], plan_hashes(C["exclude_hash_plan"])) & ~rm
            print(f"{sk}: {int(dup.sum()):,} docs identical to a {C['exclude_hash_plan']} plan doc excluded", flush=True); rm = rm | dup
        streams[sk] = (I, J, rm)
    unit = C.get("units", "gpt2"); ratio = C.get("ratio", {})
    norm = sum(v for g in C["groups"].values() for v in g.values())
    S = {}
    for g, d in C["groups"].items():
        for k, v in d.items():
            fil = k.endswith("*"); name = k.rstrip("*"); sk, sn = (name.split(":") if ":" in name else ("main", name))
            I, J, rm = streams[sk]; si = J["sources"].index(sn); cand = np.flatnonzero((I["src"] == si) & ~rm)
            r = ratio.get(name, 1.0) if unit == "tok32k" else 1.0
            S[name] = dict(stream=sk, src=sn, cand=cand, share=v / norm, group=g, filler=fil, avail=int(I["ntok"][cand].sum()), ratio=r)

    def quotas(T):   # GPT-2-token quotas for a total T (in `unit`)
        q = {}; ok = True
        for g in C["groups"]:
            mem = [n for n in S if S[n]["group"] == g]; f = [n for n in mem if S[n]["filler"]][0]; short = 0   # shortfall in unit tokens
            for n in mem:
                if n == f: continue
                want = S[n]["share"] * T / S[n]["ratio"]; q[n] = min(want, S[n]["avail"]); short += (want - q[n]) * S[n]["ratio"]
            q[f] = (S[f]["share"] * T + short) / S[f]["ratio"]; ok &= q[f] <= S[f]["avail"]
        return q, ok
    T = C["total"]
    while not quotas(T)[1]: T *= 0.995
    Q, _ = quotas(T); rep = dict(stage=stage, units=unit, requested_total=C["total"], total=T, adjusted_total=T < C["total"], share_norm=norm, sources={})
    sel = {sk: np.zeros(len(streams[sk][0]["h"]), bool) for sk in streams}
    for n, x in S.items():
        I = streams[x["stream"]][0]; cand = x["cand"]; q = Q[n]
        if x["src"] in C.get("per_tag", ()):
            tags = np.unique(I["tag"][cand]); at = {int(t): int(I["ntok"][cand[I["tag"][cand] == t]].sum()) for t in tags}; A = sum(at.values())
            pick = np.concatenate([fill(cand[I["tag"][cand] == t], I["rank"], I["ntok"], q * at[int(t)] / A) for t in tags]) if A else cand[:0]
        else: pick = fill(cand, I["rank"], I["ntok"], q)
        sel[x["stream"]][pick] = True; got = int(I["ntok"][pick].sum())
        rep["sources"][n] = dict(group=x["group"], filler=x["filler"], share_target=round(x["share"], 5), quota=int(q), ratio_32k_per_gpt2=round(x["ratio"], 4),
                                 available_after_decontam=x["avail"], used=got, docs=int(len(pick)), used_frac_of_available=round(got / max(x["avail"], 1), 4),
                                 short=bool(x["avail"] * x["ratio"] < x["share"] * T * 0.999),
                                 tags={str(int(t)): int(I["ntok"][pick[I["tag"][pick] == t]].sum()) for t in np.unique(I["tag"][pick])})
    order = [sk for sk in streams if sel[sk].any()]; idx = [np.flatnonzero(sel[sk]) for sk in order]
    lab = np.concatenate([np.full(len(x), i, np.uint8) for i, x in enumerate(idx)])
    if len(order) > 1: lab = lab[np.random.default_rng(C["seed"]).permutation(len(lab))]
    doc = np.zeros(len(lab), np.int64); gsrc = np.zeros(len(lab), np.uint8); ntok = np.zeros(len(lab), np.int64); names = []
    for i, sk in enumerate(order):
        I, J, _ = streams[sk]; m = lab == i; doc[m] = idx[i]; gsrc[m] = I["src"][idx[i]] + len(names); ntok[m] = I["ntok"][idx[i]]
        names += [(f"replay_{x}" if sk == "replay" else f"code_extra_{x}" if sk == "code_extra" else x) for x in J["sources"]]
    os.makedirs(f"{POOL_BUILD}/plans", exist_ok=True)
    np.savez(f"{POOL_BUILD}/plans/{stage}.npz", stream=lab, doc=doc, src=gsrc, ntok=ntok)
    tot = int(ntok.sum()); gs = {}
    for n, v in rep["sources"].items(): gs[v["group"]] = gs.get(v["group"], 0) + v["used"]
    est = None
    if unit == "tok32k":
        den = sum(w["used"] * w["ratio_32k_per_gpt2"] for w in rep["sources"].values())
        est = {n: round(v["used"] * v["ratio_32k_per_gpt2"] / den, 4) for n, v in rep["sources"].items()}
    rep.update(plan_tokens_gpt2=tot, plan_docs=int(len(lab)), streams=[pools[sk] for sk in order], stream_keys=order, src_names=names, val=C["val"],
               shares_actual={n: round(v["used"] / tot, 4) for n, v in rep["sources"].items()}, group_shares={g: round(v / tot, 4) for g, v in gs.items()},
               est_shares_32k=est, wall_s=round(time.time() - t0))
    jdump(rep, f"{POOL_BUILD}/plans/{stage}.json")
    status(f"select {stage}: {tot/1e9:.3f}B GPT-2 tokens, {len(lab):,} docs (total in {unit} {'ADJUSTED to ' if rep['adjusted_total'] else ''}{T/1e9:.3f}B); short: "
           + ", ".join(n for n, v in rep["sources"].items() if v["short"]))
    print("SELECT DONE", json.dumps(rep, indent=1), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
