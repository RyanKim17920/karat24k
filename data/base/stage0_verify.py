#!/usr/bin/env python
"""Extended build (extended_build) step 4: verify its bins the way train.py reads them (flat uint16 np.memmap).
Per file: tokens, bytes, docs (EOS count), EOS fraction, last token == EOS, max id (<= 50256), sha256 (recomputed,
must equal mix.json). Fiction: share of tokens in prefixes (10/25/50/100%) and 1,000 inserted docs byte-equal to fiction/*.bin docs.
SFT: mask length == tokens, mask fraction, every EOS masked, 2,000 random examples aligned (every masked span starts right after
"<|assistant|>\\n", closing EOS masked), group boundaries on doc boundaries.  Writes $GOLDEN_DATA/extended_build/verify.json.
"""
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS
import numpy as np

O = f"{GOLDEN_DATA}/extended_build"; W = f"{O}/_work"; STEP = 1 << 27


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 26)
            if not b: break
            h.update(b)
    return h.hexdigest()


def stats(p):
    a = np.memmap(p, dtype=np.uint16, mode="r"); n = len(a); ne = 0; mx = 0
    for lo in range(0, n, STEP):
        b = np.asarray(a[lo:lo + STEP]); ne += int((b == EOS).sum()); mx = max(mx, int(b.max()))
    return dict(tokens=n, bytes=os.path.getsize(p), docs=ne, eos_frac=round(ne / n, 6), last=int(a[-1]), max_id=mx, sha256=sha(p))


def main():
    import tiktoken; enc = tiktoken.get_encoding("gpt2"); R = {}; ok = True; rng = np.random.default_rng(0)
    for st in ("pretrain", "midtrain", "sft"):
        d = f"{O}/{st}"; J = json.load(open(f"{d}/mix.json")); r = {}
        for fn in ("train.bin", "val.bin"):
            s = stats(f"{d}/{fn}"); r[fn] = s
            good = s["last"] == EOS and s["max_id"] <= EOS
            if fn == "train.bin": good &= s["sha256"] == J["sha256"]["train.bin"] and s["tokens"] == J["train_tokens"] and s["docs"] == J["train_docs"]
            s["pass"] = bool(good); ok &= good
        a = np.memmap(f"{d}/train.bin", dtype=np.uint16, mode="r"); n = len(a)
        r["sample_windows"] = [enc.decode(a[x:x + 60].tolist()) for x in rng.integers(0, n - 100, 4)]
        if st in ("pretrain", "midtrain"):
            Z = np.load(f"{W}/fiction_pos_{st}.npz"); pos, L = Z["pos"], Z["len"]
            F = np.fromfile(f"{W}/fiction/{'pt' if st == 'pretrain' else 'mt'}.bin", dtype=np.uint16); fe = np.cumsum(L); fs = fe - L
            pre = {}
            for q in (0.1, 0.25, 0.5, 1.0):
                cut = int(n * q); s_ = pos < cut; tok = int(np.minimum(pos[s_] + L[s_], cut).sum() - pos[s_].sum()); pre[str(q)] = round(tok / cut, 5)
            bad = 0
            for j in rng.choice(len(pos), min(1000, len(pos)), replace=False):
                if not np.array_equal(np.asarray(a[pos[j]:pos[j] + L[j]]), F[fs[j]:fe[j]]) or (pos[j] > 0 and a[pos[j] - 1] != EOS): bad += 1
            r["fiction"] = dict(docs=int(len(pos)), tokens=int(L.sum()), share=round(L.sum() / n, 5), prefix_share=pre, spot_check_bad=bad,
                                sample=enc.decode(a[pos[0]:pos[0] + 80].tolist()))
            ok &= bad == 0
        else:
            m = np.memmap(f"{d}/train_mask.bin", dtype=np.uint8, mode="r"); S = dict(len_equal=len(m) == n)
            nm = 0; eos_unmasked = 0
            for lo in range(0, n, STEP):
                b = np.asarray(a[lo:lo + STEP]); bm = np.asarray(m[lo:lo + STEP]); nm += int(bm.sum()); eos_unmasked += int((bm[b == EOS] != 1).sum())
            S["mask_frac"] = nm / n; S["eos_unmasked"] = eos_unmasked; S["mask_sha256"] = sha(f"{d}/train_mask.bin"); S["mask_sha_ok"] = S["mask_sha256"] == J["sha256"]["train_mask.bin"]
            ends = np.concatenate([np.flatnonzero(np.asarray(a[lo:lo + STEP]) == EOS) + lo + 1 for lo in range(0, n, STEP)]); starts = np.r_[0, ends[:-1]]
            A = enc.encode_ordinary("<|assistant|>\n"); bad = 0
            for i in rng.choice(len(starts), 2000, replace=False):
                tt, mm_ = np.asarray(a[starts[i]:ends[i]]), np.asarray(m[starts[i]:ends[i]])
                if mm_[-1] != 1: bad += 1; continue
                on = np.flatnonzero(np.diff(np.concatenate([[0], mm_.astype(np.int8)])) == 1)
                if any(list(tt[j - len(A):j]) != A for j in on): bad += 1
            S["examples_checked"] = 2000; S["misaligned"] = bad
            S["groups"] = J["groups"]; S["groups_on_doc_boundary"] = all(g["start_token"] == 0 or a[g["start_token"] - 1] == EOS for g in J["groups"])
            vm = np.memmap(f"{d}/val_mask.bin", dtype=np.uint8, mode="r"); S["val_mask_len_equal"] = len(vm) == r["val.bin"]["tokens"]; S["val_mask_frac"] = float(vm.mean())
            S["val_mask_sha256"] = sha(f"{d}/val_mask.bin")
            S["pass"] = bool(S["len_equal"] and S["eos_unmasked"] == 0 and bad == 0 and S["groups_on_doc_boundary"] and S["mask_sha_ok"] and S["val_mask_len_equal"])
            ok &= S["pass"]; r["mask"] = S
        R[st] = r; print(st, json.dumps(r, default=str)[:3000], flush=True)
    R["PASS"] = bool(ok); json.dump(R, open(f"{O}/verify.json", "w"), indent=1, default=str); print("VERIFY", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
