#!/usr/bin/env python
"""Agentic/IF pool, variant-0 rendering -> GPT-2 pool in the pool format of data/pipeline (pools/<name>/pool.bin uint16, EOS 50256 after each doc,
index.npz start/ntok, docsrc.npy uint8, merge.json {"sources"}) + records.jsonl (structured, for re-rendering) + stats.json.
Length rule: 32k-tokenizer length of the rendered doc + EOS <= 2048 (the midtrain window); longer episodes -> long.jsonl (counted only).
Usage: AGENTIC_WORK=<root> AGENTIC_DOWNLOADS=<downloads> TOKJ=<tokenizer.json> python build_pool.py <source name>      (writes pools/src_<source name>)"""
import collections, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from settings import GPT2_EOS
import agentic_format as F

R = os.environ["AGENTIC_WORK"]; TOKJ = os.environ["TOKJ"]
from sources import ORDER as SOURCES, REG, ddir   # docsrc id = index in ORDER
MAXLEN = 2048


def records(n):
    """yields record | None (not parsed) | (reason, n_chars) for every row of source n"""
    import glob
    r = REG[n]; d = ddir(n); paths = []
    for g in r["args"]:
        found = sorted(glob.glob(f"{d}/{g}")); paths += found
        if not found: sys.exit(f"{n}: no file {g} in {d}, run download_pinned.py first")
    fn = getattr(F, r["parser"])
    return fn(paths, n, keep_reasoning=bool(r.get("keep_reasoning")), row_filter=r.get("row_filter")) if r["parser"] == "src_openai_msgs" else fn(paths, n)


def main():
    src = sys.argv[1]; name = f"src_{src}"
    import tiktoken
    from tokenizers import Tokenizer
    g2 = tiktoken.get_encoding("gpt2"); T = Tokenizer.from_file(TOKJ); T.encode_special_tokens = True; T.no_padding(); T.no_truncation()
    od = f"{R}/pools/{name}"; os.makedirs(od, exist_ok=True); t0 = time.time()
    C = collections.defaultdict(collections.Counter); seen = set(); recs = []
    gens = collections.defaultdict(collections.Counter)
    for r in records(src):
        if isinstance(r, tuple): C[src]["long_prefilter_chars" if r[0] == "long" else r[0]] += 1; continue
        if r is None: C[src]["parse_fail"] += 1; continue
        C[src]["parsed"] += 1
        if not any(t["role"] == "assistant" and (t["content"] or t.get("calls")) for t in r["turns"]): C[src]["no_assistant"] += 1; continue
        gens[src][r.get("gen") or REG[src]["generator"]] += 1
        if r.get("lic"): C[src]["license:" + r["lic"]] += 1
        txt = F.render(r, 0); k = F.h64(txt)
        if k in seen: C[src]["dup_exact"] += 1; continue
        seen.add(k); recs.append((src, r, txt))
    print(f"parsed in {time.time()-t0:.0f}s: {len(recs):,} unique docs", flush=True)
    L32 = np.zeros(len(recs), np.int64)
    for i in range(0, len(recs), 4096):
        enc = T.encode_batch_fast([x[2] for x in recs[i:i + 4096]], add_special_tokens=False)
        L32[i:i + len(enc)] = [len(e.ids) + 1 for e in enc]
    names = SOURCES; sid = {n: i for i, n in enumerate(names)}
    ids, starts, ntok, src_ids, n32 = [], [], [], [], []; pos = 0
    hist = collections.defaultdict(collections.Counter); long_tok = collections.Counter()
    with open(f"{od}/records.jsonl", "w") as fr, open(f"{od}/long.jsonl", "w") as fl:
        for (src, r, txt), l in zip(recs, L32):
            b = min(int(l) // 512, 16); hist[src][f"{b*512}-{b*512+511}" if b < 16 else ">=8192"] += 1
            if l > MAXLEN:
                C[src]["long_gt2048"] += 1; long_tok[src] += int(l); fl.write(json.dumps(dict(r, n_tok32k=int(l)), ensure_ascii=False) + "\n"); continue
            g = g2.encode_ordinary(txt) + [GPT2_EOS]
            ids.append(np.asarray(g, np.uint16)); starts.append(pos); ntok.append(len(g)); src_ids.append(sid[src]); n32.append(int(l)); pos += len(g)
            fr.write(json.dumps(dict(r, doc=len(starts) - 1, n_tok32k=int(l), n_tok_gpt2=len(g)), ensure_ascii=False) + "\n")
            C[src]["kept"] += 1; C[src]["kept_tok32k"] += int(l)
    np.concatenate(ids).tofile(f"{od}/pool.bin"); np.savez(f"{od}/index.npz", start=np.array(starts, np.int64), ntok=np.array(ntok, np.int64), n32=np.array(n32, np.int64))
    np.save(f"{od}/docsrc.npy", np.array(src_ids, np.uint8))
    json.dump(dict(sources=names, note="agentic/IF pool, variant-0 rendering (agentic_format.render v=0); GPT-2 ids + EOS 50256"), open(f"{od}/merge.json", "w"), indent=1)
    S = dict(name=name, docs=len(starts), gpt2_tokens=int(pos), tok32k_tokens=int(sum(n32)), maxlen=MAXLEN, per_source={k: dict(v) for k, v in C.items()},
             long_tok32k=dict(long_tok), generators={k: dict(v) for k, v in gens.items()}, registry={src: {k: REG[src][k] for k in ("repo", "license", "generator", "gen_dates")}}, len_hist_tok32k={k: dict(v) for k, v in hist.items()}, wall_s=round(time.time() - t0))
    json.dump(S, open(f"{od}/stats.json", "w"), indent=1); print(json.dumps(S, indent=1), flush=True)


if __name__ == "__main__":
    main()
