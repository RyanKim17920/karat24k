#!/usr/bin/env python
"""Combine per-source decay bins into $GOLDEN_DATA/base_build/decay/{train,val}.bin, verify every file the way train.py reads it
(np.fromfile / np.memmap, dtype uint16, no header, chunked T=1024 windows), sha256 everything, write
$GOLDEN_DATA/base_build/manifest.json. Main-phase data is NOT copied: it is $GOLDEN_DATA/fineweb-edu-100bt/{train,val}.bin (verified + hashed here).
Usage: python build_manifest.py [--skip_main_hash]      (--skip_main_hash: skip train.bin of the main phase, and its val.bin too if it is missing)"""
import argparse, hashlib, json, os, shutil, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GPT2_EOS as EOS
import numpy as np

G = f"{GOLDEN_DATA}/base_build"; DEC = f"{G}/decay"
MAIN = f"{GOLDEN_DATA}/fineweb-edu-100bt"
ORDER = ["fwedu4", "cosmo2", "smoltalk2", "tulu3", "omi2", "ot3"]   # concatenation order (irrelevant for training: chunks are permuted)
T = 1024
KNOWN_MAIN_SHA = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources.lock.json")))["main_phase"]["files"][0]["sha256"]


def sha(p, bs=1 << 26):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(bs)): h.update(b)
    return h.hexdigest()


def verify(p, tk):
    """read exactly like train.py: np.fromfile(..., dtype=np.uint16, count=nchunk*T+2), view as T-windows; decode one window"""
    n = os.path.getsize(p) // 2; assert os.path.getsize(p) % 2 == 0
    nchunk = max(1, min(1000, (n - 2) // T))
    raw = np.fromfile(p, dtype=np.uint16, count=nchunk * T + 2)
    mm = np.memmap(p, dtype=np.uint16, mode="r"); tail = np.asarray(mm[-min(n, 50_000_000):])
    rng = np.random.default_rng(0); i = int(rng.integers(0, nchunk)); win = raw[i * T:i * T + T + 2]
    assert int(tail.max()) <= EOS and int(raw.max()) <= EOS, "token id > 50256"
    return dict(tokens=n, eos_frac_tail=float((tail == EOS).mean()), last_token=int(mm[-1]), max_id=int(max(tail.max(), raw.max())),
                sample=tk.decode(win[:200].tolist())[:400])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip_main_hash", action="store_true"); a = ap.parse_args()
    import tiktoken; tk = tiktoken.get_encoding("gpt2")
    st = {s: json.load(open(f"{DEC}/{s}/stats.json")) for s in ORDER if os.path.exists(f"{DEC}/{s}/stats.json")}
    missing = [s for s in ORDER if s not in st]; print("sources present:", list(st), "missing:", missing, flush=True)
    for split in ("train", "val"):
        out = f"{DEC}/{split}.bin"; tmp = out + ".part"
        with open(tmp, "wb") as fo:
            for s in st:
                with open(f"{DEC}/{s}/{split}.bin", "rb") as fi: shutil.copyfileobj(fi, fo, 1 << 26)
        os.replace(tmp, out)
    files = {}
    for s in st:
        for split in ("train", "val"):
            p = f"{DEC}/{s}/{split}.bin"; files[p] = dict(verify(p, tk), sha256=sha(p), bytes=os.path.getsize(p))
    for split in ("train", "val"):
        p = f"{DEC}/{split}.bin"; files[p] = dict(verify(p, tk), sha256=sha(p), bytes=os.path.getsize(p))
        assert files[p]["tokens"] == sum(files[f"{DEC}/{s}/{split}.bin"]["tokens"] for s in st)
    for split in ("val",) if a.skip_main_hash else ("train", "val"):
        p = f"{MAIN}/{split}.bin"; t0 = time.time()
        if a.skip_main_hash and not os.path.exists(p): print("MISSING", p, "(not published), left out of the manifest", flush=True); continue
        files[p] = dict(verify(p, tk), sha256=sha(p), bytes=os.path.getsize(p)); print(p, "hashed", round(time.time() - t0), "s", flush=True)
    if not a.skip_main_hash: assert files[f"{MAIN}/train.bin"]["sha256"] == KNOWN_MAIN_SHA, "main train.bin sha mismatch"
    tot = sum(st[s]["train_tokens"] for s in st)
    J = dict(written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), sources=st, files=files, decay_train_tokens=tot)
    json.dump(J, open(f"{G}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
