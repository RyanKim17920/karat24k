#!/usr/bin/env python
"""Extension step 4: verify hq_pretrain_ext/ + midtrain_ext/ (read the way train.py reads: flat uint16 memmap) and re-check the (unchanged) sft mask.
Checks: base prefix byte-identical (sha256 of the first base bytes == base sha256), whole-file sha256 == mix.json, last token EOS, max id 50256,
doc counts; extension docs: none in forbid.npy (base train/val), unique within the file, hq ext and midtrain ext disjoint; midtrain ext chat
docs prompt-disjoint from sft (sampled); decoded windows from the extension; sft mask length/EOS/assistant-boundary alignment.
Writes $GOLDEN_DATA/base_build/ext_work/verify.json.
"""
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS, workers
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_hq import ukey, USER_RE, in_sorted, EXT_W
from ext_forbid import bounds, mm, hash_job

G = f"{GOLDEN_DATA}/base_build"


def sha(p, n=None):
    h = hashlib.sha256(); left = n if n is not None else os.path.getsize(p)
    with open(p, "rb") as f:
        while left > 0:
            b = f.read(min(1 << 26, left))
            if not b: break
            h.update(b); left -= len(b)
    return h.hexdigest()


def main():
    import tiktoken; enc = tiktoken.get_encoding("gpt2")
    forbid = np.load(f"{EXT_W}/forbid.npy"); sftk = np.load(f"{EXT_W}/sft_keys.npy"); R = {}; ok = True; ext_h = {}
    rng = np.random.default_rng(0)
    with Pool(workers()) as pool:
        for name in ("hq_pretrain_ext", "midtrain_ext"):
            d = f"{G}/{name}"; J = json.load(open(f"{d}/mix.json")); p = f"{d}/train.bin"; a = mm(p); n = len(a); P = J["prefix"]
            r = dict(tokens=n, bytes=os.path.getsize(p), last=int(a[-1]))
            r["prefix_sha_ok"] = sha(p, 2 * P["tokens"]) == P["sha256"]; r["sha256"] = sha(p); r["sha_ok"] = r["sha256"] == J["sha256"]["train.bin"]
            mx = 0
            for lo in range(0, n, 1 << 28): mx = max(mx, int(a[lo:lo + (1 << 28)].max()))
            r["max_id"] = mx
            s, e = bounds(p); r["docs"] = len(s); r["docs_ok"] = len(s) == J["train_docs"]
            x = np.searchsorted(s, P["tokens"]); assert s[x] == P["tokens"], "extension does not start at a doc boundary"
            hs = np.concatenate(list(pool.imap(hash_job, [(p, s[i:i + 50000], e[i:i + 50000]) for i in range(x, len(s), 50000)], chunksize=2)))
            r["ext_docs"] = len(hs); r["ext_in_forbid"] = int(in_sorted(hs, forbid).sum()); u = np.unique(hs); r["ext_dup_docs"] = len(hs) - len(u); ext_h[name] = u
            r["tokens_ok"] = n == J["train_tokens"] and n - P["tokens"] == J["extension"]["tokens"]
            win = []
            for st in rng.integers(P["tokens"], n - 1100, 4): win.append(enc.decode(a[st:st + 60].tolist()))
            r["sample_windows_ext"] = win
            if name == "midtrain_ext":
                pick = rng.choice(np.arange(x, len(s)), min(30000, len(s) - x), replace=False); keys = []
                for i in pick:
                    m = USER_RE.search(enc.decode(a[s[i]:min(e[i] - 1, s[i] + 4096)].tolist()))
                    if m: keys.append(ukey(m.group(1)))
                r["ext_sample_chat_docs"] = len(keys); r["ext_sample_sft_prompt_hits"] = int(in_sorted(np.array(keys, np.uint64), sftk).sum())
            r["pass"] = (r["prefix_sha_ok"] and r["sha_ok"] and r["last"] == EOS and mx <= EOS and r["docs_ok"] and r["tokens_ok"]
                         and r["ext_in_forbid"] == 0 and r["ext_dup_docs"] == 0 and r.get("ext_sample_sft_prompt_hits", 0) == 0)
            ok &= r["pass"]; R[name] = r; print(name, json.dumps({k: v for k, v in r.items() if k != "sample_windows_ext"}), flush=True)
            for w in win: print("   ", repr(w), flush=True)
    R["hq_mt_ext_overlap"] = int(len(np.intersect1d(ext_h["hq_pretrain_ext"], ext_h["midtrain_ext"]))); ok &= R["hq_mt_ext_overlap"] == 0
    # sft (unchanged) mask alignment
    t, m = mm(f"{G}/sft/train.bin"), np.memmap(f"{G}/sft/train_mask.bin", dtype=np.uint8, mode="r")
    S = dict(len_equal=len(t) == len(m)); s, e = bounds(f"{G}/sft/train.bin"); bad = 0; A = enc.encode_ordinary("<|assistant|>\n")
    for i in rng.choice(len(s), 2000, replace=False):
        tt, mm_ = np.asarray(t[s[i]:e[i]]), np.asarray(m[s[i]:e[i]])
        if mm_[-1] != 1: bad += 1; continue
        on = np.flatnonzero(np.diff(np.concatenate([[0], mm_.astype(np.int8)])) == 1)   # masked spans start right after "<|assistant|>\n"
        if any(list(tt[j - len(A):j]) != A for j in on): bad += 1
    S["docs_checked"] = 2000; S["misaligned"] = bad; S["pass"] = S["len_equal"] and bad == 0; ok &= S["pass"]; R["sft_mask"] = S
    R["PASS"] = bool(ok); json.dump(R, open(f"{EXT_W}/verify.json", "w"), indent=1, default=str)
    print("sft_mask", S, "hq_mt_ext_overlap", R["hq_mt_ext_overlap"], "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
