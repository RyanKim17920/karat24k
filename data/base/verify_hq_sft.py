#!/usr/bin/env python
"""Verify hq_pretrain/ + sft/ (read exactly like train.py: flat uint16 np.memmap / np.fromfile, T=1024 windows), sha256 every
file, check the SFT mask (same length, values {0,1}, EOS always 1, every masked span starts right after "<|assistant|>\\n",
segment tokenization == whole-text tokenization), print 3 random SFT windows with [masked] spans bracketed, and write
base_build/hq_sft_manifest.json. Usage: python verify_hq_sft.py"""
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS
import numpy as np

G = f"{GOLDEN_DATA}/base_build"; HQ = f"{G}/hq_pretrain"; MT = f"{G}/midtrain"; SFT = f"{G}/sft"
T = 1024


def sha(p, bs=1 << 26):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(bs)): h.update(b)
    return h.hexdigest()


def loader_check(p, tk):
    """read the file as flat uint16 with np.fromfile and np.memmap, in windows of T+2 tokens"""
    n = os.path.getsize(p) // 2; assert os.path.getsize(p) % 2 == 0
    nchunk = max(1, min(1000, (n - 2) // T))
    raw = np.fromfile(p, dtype=np.uint16, count=nchunk * T + 2)
    mm = np.memmap(p, dtype=np.uint16, mode="r")
    mx = 0; eos = 0
    for a0 in range(0, n, 1 << 29):
        s = np.asarray(mm[a0:a0 + (1 << 29)]); mx = max(mx, int(s.max())); eos += int((s == EOS).sum())
    assert mx <= EOS, f"{p}: token id {mx} > 50256"
    assert int(mm[-1]) == EOS, f"{p}: does not end in EOS"
    win = np.stack([np.asarray(mm[i * T:i * T + T + 2]) for i in range(min(4, (n - 2) // T))]).astype(np.int64)
    assert win.shape[1] == T + 2
    i = int(np.random.default_rng(0).integers(0, nchunk))
    return dict(tokens=n, bytes=os.path.getsize(p), docs=eos, eos_frac=eos / n, max_id=mx, last_token=int(mm[-1]),
                sample=tk.decode(raw[i * T:i * T + 120].tolist()))


def bracket(ids, m, tk):
    """decode runs of equal mask as whole strings (no per-token UTF-8 breakage); masked runs wrapped in [ ]"""
    ids, m = ids.tolist(), m.tolist(); out, i = [], 0
    while i < len(ids):
        j = i
        while j < len(ids) and m[j] == m[i]: j += 1
        t = tk.decode(ids[i:j]); out.append(f"[{t}]" if m[i] else t); i = j
    return "".join(out)


def mask_check(tp, mp, tk, rng):
    a = np.memmap(tp, dtype=np.uint16, mode="r"); m = np.memmap(mp, dtype=np.uint8, mode="r")
    assert len(a) == len(m), f"length mismatch {len(a)} != {len(m)}"
    hdr = np.asarray(tk.encode_ordinary("<|assistant|>\n"), np.uint16); L = len(hdr)
    n = len(a); tot1 = 0; starts = 0; bad_start = 0; eos_bad = 0; bad_val = 0; C = 1 << 28
    for a0 in range(0, n, C):
        a1 = min(n, a0 + C); x = np.asarray(a[a0:a1]); y = np.asarray(m[a0:a1])
        bad_val += int((y > 1).sum()); tot1 += int(y.sum()); eos_bad += int((y[x == EOS] != 1).sum())
        prev = np.asarray(m[a0 - 1:a1 - 1]) if a0 > 0 else np.concatenate([[0], y[:-1]]).astype(np.uint8)
        st = np.flatnonzero((y == 1) & (prev == 0)) + a0; starts += len(st)
        st = st[st >= L]
        if len(st):
            b0 = max(0, a0 - L); xx = np.asarray(a[b0:a1]); r = st - b0
            bad_start += int((xx[r[:, None] - L + np.arange(L)] != hdr).any(1).sum())
    assert bad_val == 0 and eos_bad == 0 and bad_start == 0, f"mask check failed: vals>1 {bad_val}, EOS w/ mask0 {eos_bad}, span starts w/o header {bad_start}"
    # re-tokenization: 300 random whole examples decode -> encode_ordinary == ids
    ok = 0
    for _ in range(300):
        s = int(rng.integers(0, n - 200000)); seg = np.asarray(a[s:s + 200000]); e = np.flatnonzero(seg == EOS)
        if len(e) < 2: continue
        ids = seg[e[0] + 1:e[1]].tolist(); assert ids == tk.encode_ordinary(tk.decode(ids)), "re-tokenization mismatch"; ok += 1
    wins = []
    for _ in range(3):
        s = int(rng.integers(0, n - T - 2)); wins.append(dict(offset=s, mask_frac=float(np.asarray(m[s:s + T]).mean()),
                                                           text=bracket(np.asarray(a[s:s + T]), np.asarray(m[s:s + T]), tk)))
    return dict(tokens=n, masked=tot1, mask_frac=tot1 / n, masked_spans=starts, retok_ok=ok, windows=wins)


def main():
    import tiktoken; tk = tiktoken.get_encoding("gpt2"); rng = np.random.default_rng(12345); t0 = time.time()
    R = dict(written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), files={})
    for p in [f"{HQ}/train.bin", f"{HQ}/val.bin", f"{MT}/train.bin", f"{MT}/val.bin", f"{SFT}/train.bin", f"{SFT}/val.bin"]:
        R["files"][p] = loader_check(p, tk); R["files"][p]["sha256"] = sha(p); print(p, {k: v for k, v in R["files"][p].items() if k != "sample"}, flush=True)
    for p in [f"{SFT}/train_mask.bin", f"{SFT}/val_mask.bin"]:
        R["files"][p] = dict(tokens=os.path.getsize(p), bytes=os.path.getsize(p), sha256=sha(p))
    for split in ("train", "val"):
        R[f"sft_{split}_mask"] = mask_check(f"{SFT}/{split}.bin", f"{SFT}/{split}_mask.bin", tk, rng)
        print(f"SFT {split}: mask frac {R[f'sft_{split}_mask']['mask_frac']:.4f}, spans {R[f'sft_{split}_mask']['masked_spans']:,}, retok OK {R[f'sft_{split}_mask']['retok_ok']}", flush=True)
    sm = json.load(open(f"{SFT}/mix.json")); R["sft_halves"] = []
    m = np.memmap(f"{SFT}/train_mask.bin", dtype=np.uint8, mode="r")
    for g in sm["groups"]:   # per-half mask fraction + one decoded window from each half
        a0, a1 = g["start_token"], g["end_token"]; mf = float(sum(int(np.asarray(m[i:min(a1, i + (1 << 28))]).sum()) for i in range(a0, a1, 1 << 28)) / max(1, a1 - a0))
        o = int(rng.integers(a0, max(a0 + 1, a1 - T - 2))); tt = np.memmap(f"{SFT}/train.bin", dtype=np.uint16, mode="r")
        R["sft_halves"].append(dict(g, mask_frac=mf, window=bracket(np.asarray(tt[o:o + T]), np.asarray(m[o:o + T]), tk)))
        print(f"\n===== SFT half '{g['group']}' tokens [{a0:,}, {a1:,}) mask frac {mf:.4f}; window @ {o:,} =====\n{R['sft_halves'][-1]['window']}\n", flush=True)
    for w in R["sft_train_mask"]["windows"]:
        print(f"\n===== SFT train window @ {w['offset']:,} (mask frac {w['mask_frac']:.3f}) =====\n{w['text']}\n", flush=True)
    for d in (HQ, MT, SFT):
        mj = json.load(open(f"{d}/mix.json"))
        for k, h in mj["sha256"].items(): assert R["files"][f"{d}/{k}"]["sha256"] == h, f"sha mismatch vs mix.json {d}/{k}"
        R[os.path.basename(d) + "_mix"] = mj
        R[os.path.basename(d) + "_sources"] = {s: json.load(open(f"{d}/{s}/stats.json")) for s in mj["sources"]}
    R["wall_s"] = round(time.time() - t0)
    json.dump(R, open(f"{G}/hq_sft_manifest.json", "w"), indent=1)
    print("VERIFY OK", flush=True)


if __name__ == "__main__":
    main()
