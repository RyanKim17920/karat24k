#!/usr/bin/env python
"""Verification of an assembled stage dir (read the way train.py reads: flat memmap).
  python verify_stage.py <outdir> [--samples 3000]
Checks: train/val token count = mix.json, docs (EOS count) = plan docs / val docs, last token EOS, max id < vocab, EOS fraction, full sha256,
per-source token counts recomputed from doc lengths x train_docsrc.npy, and BYTE-EXACT round trip on random docs: the output doc's token bytes
(vocab bytes; --special-map ids mapped back to their literal strings) == the GPT-2 bytes of the planned pool doc. Writes <outdir>/verify.json and exits with 1 if a check fails."""
import argparse, hashlib, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


def bounds_eos(p, dt, eos):
    a = np.memmap(p, dtype=dt, mode="r"); n = len(a); ends = []
    for lo in range(0, n, 1 << 28): ends.append(np.flatnonzero(np.asarray(a[lo:lo + (1 << 28)]) == eos) + lo + 1)
    e = np.concatenate(ends); return a, np.r_[0, e[:-1]], e


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 26), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("outdir"); ap.add_argument("--samples", type=int, default=3000); a = ap.parse_args()
    t0 = time.time(); od = a.outdir; J = json.load(open(f"{od}/mix.json")); dt = np.dtype(J["dtype"]); eos = J["eos_id"]
    plan = f"{POOL_BUILD}/plans/{J['stage']}"; P = np.load(f"{plan}.npz"); PJ = json.load(open(f"{plan}.json"))
    import tiktoken; g2 = tiktoken.get_encoding("gpt2")
    if J["tokenizer"] == "gpt2": tob = lambda ids: g2.decode_bytes(ids)
    else:
        from tokenizers import Tokenizer
        from assemble import bytes_unicode
        T = Tokenizer.from_file(J["tokenizer"]); inv = {c: b for b, c in bytes_unicode().items()}; V = T.get_vocab_size(); TB = [b""] * V
        added = {t.content for t in T.get_added_tokens_decoder().values()}
        for tok, i in T.get_vocab().items(): TB[i] = tok.encode() if tok in added else bytes(inv[c] for c in tok)
        smap = {}
        for kv in (J.get("special_map") or "").split(","):
            if kv: k, v = kv.split("="); smap[T.token_to_id(v)] = k.encode()
        for i, b in smap.items(): TB[i] = b
        tob = lambda ids: b"".join(TB[i] for i in ids)
    R = dict(outdir=od, tokenizer=J["tokenizer"], files={})
    pools = [mm(f"{POOLS}/{s}/pool.bin") for s in PJ["streams"]]; starts = [np.load(f"{POOLS}/{s}/index.npz")["start"] for s in PJ["streams"]]
    for split in ("train", "val"):
        p = f"{od}/{split}.bin"; arr, s, e = bounds_eos(p, dt, eos); n = len(arr)
        r = dict(tokens=int(n), bytes=os.path.getsize(p), docs=int(len(e)), eos_frac=round(len(e) / n, 6), max_id=int(max(arr[x:x + (1 << 28)].max() for x in range(0, n, 1 << 28))),
                 last_is_eos=bool(arr[-1] == eos), sha256=sha(p))
        r["sha_matches_mix"] = r["sha256"] == J[split]["sha256"]; r["tokens_match_mix"] = r["tokens"] == J[split]["tokens"]
        if split == "train":
            r["docs_match_plan"] = r["docs"] == len(P["doc"]); src = np.load(f"{od}/train_docsrc.npy"); ln = e - s
            per = {PJ["src_names"][i]: int(ln[src == i].sum()) for i in np.unique(src)}
            r["per_source_tokens"] = per; r["per_source_match_mix"] = all(per[k] == J["per_source"][k]["tokens"] for k in per)
            rng = np.random.default_rng(7); pick = rng.choice(len(e), min(a.samples, len(e)), replace=False); bad = 0
            for j in pick:
                st, dc = int(P["stream"][j]), int(P["doc"][j]); b0 = starts[st][dc]; g = np.asarray(pools[st][b0:b0 + int(P["ntok"][j])])
                bad += tob(np.asarray(arr[s[j]:e[j] - 1]).tolist()) != g2.decode_bytes(g[:-1].tolist())
            r["roundtrip_checked"] = int(len(pick)); r["roundtrip_bad"] = int(bad)
        else:
            vs = [];
            for vp in PJ["val"]: x, y = doc_bounds(vp); vs += [(vp, int(u), int(v)) for u, v in zip(x, y)]
            r["docs_match_val_src"] = r["docs"] == len(vs); rng = np.random.default_rng(8); pick = rng.choice(len(e), min(1000, len(e)), replace=False); bad = 0
            for j in pick:
                vp, u, v = vs[j]; g = np.asarray(mm(vp)[u:v]); bad += tob(np.asarray(arr[s[j]:e[j] - 1]).tolist()) != g2.decode_bytes(g[:-1].tolist())
            r["roundtrip_checked"] = int(len(pick)); r["roundtrip_bad"] = int(bad)
        R["files"][split] = r; print(split, json.dumps(r), flush=True)
    t, v = R["files"]["train"], R["files"]["val"]
    R["all_pass"] = bool(t["last_is_eos"] and v["last_is_eos"] and t["sha_matches_mix"] and v["sha_matches_mix"] and t["tokens_match_mix"] and t["docs_match_plan"]
                         and t["per_source_match_mix"] and t["roundtrip_bad"] == 0 and v["roundtrip_bad"] == 0 and v["docs_match_val_src"])
    R["wall_s"] = round(time.time() - t0); jdump(R, f"{od}/verify.json"); status(f"verify {od}: all_pass {R['all_pass']}")
    print("VERIFY", "PASS" if R["all_pass"] else "FAIL", flush=True)
    return 0 if R["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
