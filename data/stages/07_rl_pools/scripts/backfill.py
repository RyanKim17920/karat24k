#!/usr/bin/env python3
"""Steps 2 to 4 of the backfill (2026-12-08).
  backfill.py prep [source ...]    render and tokenize, the same as finalize.py prep -> $RL_WORK/backfill/stage/<source>.prep.jsonl
  backfill.py filter [domain ...]  drop unusable answers, duplicates and near duplicates of the first pools or of an earlier source, and
                                   problems of the APPS and CodeContests test splits -> $RL_WORK/backfill/cand/<source>.prep.jsonl
  backfill.py select [domain ...]  keep the items of the release -> $RL_WORK/backfill/final/<domain>.jsonl

select does not repeat the decontamination and the sampling. The training corpora that the decontamination read are not available (README.md).
An item belongs to the release when its ukey is in data/common/rl_ukeys.npy, the pinned keys of all RL prompts."""
import collections, glob, gzip, json, os, re, sys
import numpy as np
from common import BF_STAGE, CAND, DL, FINAL, FIRST, RECIPE, STAGE_DIR, UKEYS_FIRST, UKEYS_RELEASE, WORK, T, chunks, h64, jdump, jl_read, jl_write, run_jobs
from decon import words
from finalize import dedup_key, final_item, prep_one

ORDER = {     # per domain. Deduplication keeps the item of the earlier source.
    "math": ["cascade", "polaris", "deepmath", "dapo", "acereason", "omr_rl", "deepscaler"],
    "code": ["taco", "synthetic1", "nemo_cc", "xcoder"],
    "agentic": ["toolace_rest", "synth_apigen", "xlam_irrel"],
}
LICENSE = dict(   # written to meta.license of every item, so the text is part of the output bytes
    cascade="cc-by-4.0",
    polaris="apache-2.0",
    deepmath="mit",
    dapo="apache-2.0",
    acereason="cc-by-4.0",
    omr_rl="cc-by-4.0",
    deepscaler="mit",
    taco="mit",
    synthetic1="apache-2.0",
    nemo_cc="cc-by-sa-4.0 (card header; body says CC-BY-4.0)",
    xcoder="apache-2.0",
    toolace_rest="apache-2.0",
    synth_apigen="apache-2.0",
    xlam_irrel="cc-by-4.0",
)


# ------------------------------------------------------------------ math answers
MC = re.compile(r"^\s*\(?\s*(\\text\{\s*)?\(?([A-E])\)?\s*\}?\s*\)?\s*$")
ALLOW_W = {"pi", "sqrt", "infty", "infinity", "cdot", "times", "frac", "dfrac", "tfrac", "log", "ln", "sin", "cos", "tan", "cot", "sec", "csc", "arcsin",
           "arccos", "arctan", "exp", "max", "min", "mod", "gcd", "lcm", "det", "deg", "circ", "left", "right", "text", "mathrm", "mathbf", "operatorname",
           "le", "ge", "leq", "geq", "neq", "approx", "cup", "cap", "emptyset", "varnothing", "mid", "pmod", "bmod", "binom", "choose", "dots", "ldots",
           "cdots", "quad", "mathbb", "boxed", "begin", "end", "pmatrix", "bmatrix", "matrix", "array", "displaystyle", "prime", "sinh", "cosh", "tanh", "lim"}
MULTI_Q = [re.compile(r"(^|[\s:.;])\((1|I|i)\)\s*\S[\s\S]*?(^|[\s:.;])\((2|II|ii)\)\s*\S"), re.compile(r"(^|\n)\s*\(?a\)\s+\S[\s\S]*\n\s*\(?b\)\s+\S"),
           re.compile(r"\bpart\s*\(?(a|1|i)\)?[\s\S]*\bpart\s*\(?(b|2|ii)\)?", re.I)]
PROOF = re.compile(r"\b(prove|proof|show that|demonstrate that|verify that|justify)\b", re.I)


def math_check(it):
    """-> None (ok) or a reject reason."""
    from rl.rewards import math as RM
    q = it["messages"][0]["content"]; a = it["answer"].strip()
    if "\\boxed" in a:
        b = RM.last_boxed(a)
        if b is None: return "answer_boxed_unparsable"
        a = it["answer"] = b.strip()
    a = re.sub(r"^\$+|\$+$", "", a).strip(); it["answer"] = a
    if not a: return "answer_empty"
    if len(a) > 80: return "answer_too_long"
    if MC.match(a): return "answer_multiple_choice"
    w = re.findall(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", a))
    if any(x.lower() in ("yes", "no", "true", "false") for x in w): return "answer_binary"
    if [x for x in w if x.lower() not in ALLOW_W and len(x) >= 3]: return "answer_text"
    if re.search(r";|\\text\{\s*and\s*\}|\band\b|\bor\b|\n", a): return "answer_multi_part"
    if PROOF.search(q): return "proof"
    if any(r.search(q) for r in MULTI_Q): return "question_multi_part"
    r = RM.score(dict(answer=a), "\\boxed{" + a + "}")
    if not r["success"]: return "gold_fails_checker"
    return None


# ------------------------------------------------------------------ near duplicates: token 13-grams of the user turns
N, MIN_DISTINCT = 13, 5
_P = np.uint64(0x100000001B3 * 0x9E37 | 1)
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def mix64(x):
    x = x ^ (x >> np.uint64(30)); x = x * _M1; x = x ^ (x >> np.uint64(27)); x = x * _M2; return x ^ (x >> np.uint64(31))


def gram_hashes(tok, n=N):
    """uint64 hash of every n-token window of tok (1-D int array) -> len(tok)-n+1 values (empty if shorter)."""
    t = np.asarray(tok).astype(np.uint64) + np.uint64(1); L = len(t) - n + 1
    if L <= 0: return np.zeros(0, np.uint64)
    h = np.zeros(L, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n): h = h * _P + t[k:k + L]
        return mix64(h)


def distinct_ok(tok, n=N, k=MIN_DISTINCT):
    t = np.asarray(tok)
    if len(t) < n: return np.zeros(0, bool)
    w = np.sort(np.lib.stride_tricks.sliding_window_view(t, n), axis=1)
    return (np.diff(w, axis=1) != 0).sum(1) + 1 >= k


def item_grams(msgs_tok):
    """unique filtered gram hashes of one item (list of token arrays, one per user message)."""
    hs = [gram_hashes(t)[distinct_ok(t)] for t in msgs_tok if len(t) >= N]
    return np.unique(np.concatenate(hs)) if hs else np.zeros(0, np.uint64)


def user_grams(items):
    """unique filtered token 13-gram hashes of each item's user turns (rule of the removal pass, see README.md: each message alone, >= 5 distinct tokens)."""
    flat = [(k, m.get("content") or "") for k, it in enumerate(items) for m in it["messages"] if m["role"] == "user"]
    per = collections.defaultdict(list)
    for block in chunks(flat):
        for (k, _), e in zip(block, T.encode_batch([u for _, u in block])): per[k].append(np.asarray(e, np.int64))
    return [item_grams(per.get(k, [])) for k in range(len(items))]


class NearDup:
    """gram -> owner item index (first owner wins). cover(item) = max over single owners of shared grams / item grams."""
    def __init__(self): self.owner = {}; self.names = []

    def best(self, grams):
        if not len(grams): return 0.0, None, 0
        c = collections.Counter(self.owner[g] for g in grams.tolist() if g in self.owner)
        if not c: return 0.0, None, 0
        o, n = c.most_common(1)[0]
        return n / len(grams), self.names[o], n

    def add(self, grams, name):
        i = len(self.names); self.names.append(name)
        for g in grams.tolist(): self.owner.setdefault(g, i)


def code_exclusion():
    """problem statements of the APPS test split and the CodeContests test and validation splits."""
    import pyarrow.parquet as pq
    probs = [(f"apps_test/{r['id']}", r["question"]) for r in jl_read(f"{DL}/codeparrot__apps/test.jsonl")]
    for p in glob.glob(f"{DL}/deepmind__code_contests/data/*.parquet"):
        split = os.path.basename(p).split("-")[0]
        probs += [(f"code_contests/{split}/{r['name']}", r["description"]) for r in pq.read_table(p, columns=["name", "description"]).to_pylist()]
    return probs


def cmd_filter(doms):
    rl_keys = set(np.load(UKEYS_FIRST).tolist())
    excl = code_exclusion()
    xidx = collections.defaultdict(set); xnorm = {}
    for nid, txt in excl:
        w = words(txt); xnorm[" ".join(words(txt, mask=False))] = nid
        for i in range(len(w) - 12): xidx[tuple(w[i:i + 13])].add(nid)
    xg = {k: v for k, v in xidx.items() if len(v) <= 3 and len(set(k)) >= 5}       # drop boilerplate grams shared by > 3 test problems
    print("exclusion index", len(excl), "problems", len(xg), "grams", flush=True)
    report = {}
    for dom in doms or ORDER:
        ND = NearDup(); seen_text = set(); seen_ukey = set()
        first = [it for sp in ("train", "panel") for it in jl_read(f"{FIRST}/{dom}/{sp}.jsonl")]
        for it in first:
            seen_text.add(dedup_key(it)); seen_ukey.add(it["ukey"]); seen_ukey.update((it.get("meta") or {}).get("alt_ukeys") or [])
        og = user_grams(first)
        for it, g in zip(first, og): ND.add(g, "existing:" + it["id"])
        print(dom, "existing indexed", len(first), flush=True)
        for s in ORDER[dom]:
            p = f"{BF_STAGE}/{s}.prep.jsonl"
            items = sorted(jl_read(p), key=lambda x: h64(f"{s}|{x['rid']}"))
            st = collections.Counter(n_in=len(items)); kept = []
            grams = user_grams(items)
            for it, g in zip(items, grams):
                r = None
                if dom == "math": r = math_check(it)
                if r is None:
                    keys = {it["ukey"], *(it.get("alt_ukeys") or [])}
                    if keys & rl_keys: r = "rl_holdout_key"
                    elif keys & seen_ukey: r = "dup_ukey"
                    elif dedup_key(it) in seen_text: r = "dup_text"
                if r is None and dom == "code":
                    u = "\n".join(m["content"] for m in it["messages"] if m["role"] == "user"); w = words(u)
                    if " ".join(words(u, mask=False)) in xnorm: r = "bench_test_split_exact"
                    else:
                        c = collections.Counter(n for i in range(len(w) - 12) for n in xg.get(tuple(w[i:i + 13]), ()))
                        if c and c.most_common(1)[0][1] >= max(3, 0.2 * max(1, len(w) - 12)): r = "bench_test_split_13gram"; it.setdefault("meta", {})["excl_hit"] = c.most_common(1)[0][0]
                if r is None:
                    cov, other, n = ND.best(g)
                    if cov >= 0.5 and n >= 3: r = "near_dup_existing" if other.startswith("existing:") else "near_dup_new"
                if r: st[r] += 1; continue
                seen_text.add(dedup_key(it)); seen_ukey.add(it["ukey"]); seen_ukey.update(it.get("alt_ukeys") or [])
                ND.add(g, f"{s}:{it['rid']}"); kept.append(it)
            st["kept"] = jl_write(f"{CAND}/{s}.prep.jsonl", kept)
            report[s] = dict(st); print(s, json.dumps(dict(st)), flush=True)
    jdump(report, f"{WORK}/backfill/filter_report.json")


# ------------------------------------------------------------------ select
def select(dom):
    release = set(np.load(UKEYS_RELEASE).tolist()); R = RECIPE["backfill"]; rows = []; counts = {}
    verdicts = json.loads(gzip.open(f"{STAGE_DIR}/code_verdicts.json.gz").read()) if dom == "code" else {}
    for s in ORDER[dom]:
        kept = [it for it in jl_read(f"{CAND}/{s}.prep.jsonl") if it["ukey"] in release]
        for it in kept:
            if dom == "code":         # verdict = [status, index of the reference program that passed every test, trivial tests]
                status, ref, trivial = verdicts[s][it["rid"]]
                assert status in ("pass", "no_ref") and not trivial, (s, it["rid"], status, trivial)
                if status == "pass": it["ref_solution"] = it["ref_candidates"][ref]
                it["meta"]["validated"] = status == "pass"
            it["meta"]["license"] = LICENSE[s]; it["meta"]["backfill"] = "2026-12-08"
        assert R["cap"][s] is None or len(kept) <= R["cap"][s], (s, len(kept), "more items than the cap of the released selection")
        assert sum(not it["meta"].get("validated", True) for it in kept) <= R["unvalidated_cap"].get(s, len(kept)), s
        counts[s] = len(kept); rows += kept
    rows.sort(key=lambda x: h64(f"order|{x['src']}|{x['rid']}"))
    jl_write(f"{FINAL}/{dom}.jsonl", (final_item(x) for x in rows)); print(dom, len(rows), json.dumps(counts), flush=True)


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        names = names or [s for v in ORDER.values() for s in v]
        for _ in run_jobs(prep_one, [(s, BF_STAGE) for s in names]): pass
    elif cmd == "filter": cmd_filter(names)
    elif cmd == "select":
        for d in names or ORDER: select(d)
    else: sys.exit(f"unknown command {cmd}")
