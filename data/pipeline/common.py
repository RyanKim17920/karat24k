"""Shared paths/helpers of the pool pipeline. Pools are GPT-2 token ids (tiktoken gpt2 encode_ordinary, uint16, EOS 50256 after each doc):
GPT-2 is byte-level BPE, so decoding a pool doc gives back the exact UTF-8 bytes of the source text -> the pools are tokenizer-independent
and the final tokenizer is applied only in assemble.py."""
import hashlib, json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../common"))
from settings import GOLDEN_DATA, GOLDEN_REPO, GPT2_EOS as EOS, recipe, workers
import numpy as np

sys.path.insert(0, f"{GOLDEN_REPO}/data/base")
POOL_BUILD = os.environ.get("POOL_ROOT", f"{GOLDEN_DATA}/pool_build")   # the document pools. Override only for tests
POOLS = f"{POOL_BUILD}/pools"
DL = f"{POOL_BUILD}/_dl"
G = f"{GOLDEN_DATA}/base_build"
EXT_BUILD = f"{GOLDEN_DATA}/extended_build"   # the extended build of Stage 0
RECIPE = recipe(os.path.dirname(os.path.abspath(__file__)))   # budgets, shares and seeds
# Part of the random seeds of pool.py and merge.py. The numbers are fixed: another number changes the document order of a pool and train.bin.
STAGE_SEED = RECIPE["stage_seed"]
TOK = os.environ.get("TOK", f"{GOLDEN_DATA}/extended_tokens/tokenizer/tokenizer.json")   # the 32k tokenizer of the final build
META = np.dtype([("h", "<u8"), ("rank", "<u4"), ("tag", "u1")])   # per-doc sidecar written next to every bucket


def doc_hash(ids):   # == prep_hq.doc_hash (tokens incl. EOS)
    return int.from_bytes(hashlib.blake2b(np.asarray(ids, np.uint16).tobytes(), digest_size=8).digest(), "little")


def in_sorted(x, s):   # for every value of x: is it in the sorted array s
    if len(s) == 0 or len(x) == 0: return np.zeros(len(x), bool)
    i = np.searchsorted(s, x); i[i == len(s)] = 0
    return s[i] == x


def mm(p, dt=np.uint16): return np.memmap(p, dtype=dt, mode="r")


def doc_bounds(p, step=1 << 28):
    a = mm(p); n = len(a); ends = []
    for lo in range(0, n, step): ends.append(np.flatnonzero(np.asarray(a[lo:lo + step]) == EOS) + lo + 1)
    e = np.concatenate(ends) if ends else np.zeros(0, np.int64)
    assert n == 0 or e[-1] == n, f"{p} does not end in EOS"
    return np.r_[0, e[:-1]].astype(np.int64), e.astype(np.int64)


BENCH_MATH = f"bench={POOL_BUILD}/contam/bench_math.pkl"   # the full item table, as an argument of decon.py


def run_step(script, *args):
    """run another script of this folder"""
    print("RUN", script, *args, flush=True)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), script), *args], check=True, stdin=subprocess.DEVNULL)


def assemble_final(stage):
    """write and verify final_build/{pretrain,midtrain} of the stage {pretrain,midtrain}_release with the 32k tokenizer"""
    out = f"{GOLDEN_DATA}/final_build/{stage.removesuffix('_release')}"
    run_step("assemble.py", stage, TOK, out, *(["--special-map", "fim"] if stage.startswith("midtrain") else [])); run_step("verify_stage.py", out)


def jdump(o, p):
    json.dump(o, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)


def status(line):
    import time
    with open(f"{POOL_BUILD}/STATUS.md", "a") as f: f.write(f"- {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}: {line}\n")
