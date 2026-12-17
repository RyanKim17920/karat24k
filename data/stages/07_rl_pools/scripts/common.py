"""Paths and helpers of the RL pool build. build.sh sets RL_DL, RL_WORK, RL_OUT and DECON_OUT."""
import hashlib, itertools, json, multiprocessing, os, re, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parents[1]
DATA = STAGE_DIR.parents[1]                                    # data/
for p in (DATA / "stages/02_midtrain1/scripts", DATA / "common", DATA.parent):
    if str(p) not in sys.path: sys.path.append(str(p))
from agentic_format import _args as parse_args, clean, norm_tool        # noqa: E402,F401  stage 02: argument and tool-schema parsing
from rl_holdout import ukey                                    # noqa: E402,F401  hash of a first user turn, shared with stages 03 and 04
from settings import recipe, workers                           # noqa: E402
from rl import template as T                                   # noqa: E402,F401  chat template and tokenizer of the model
from rl.environments.recorded import validate_call             # noqa: E402,F401  -> "" when a call fits the schema of its tool

DL = os.environ.get("RL_DL", "_src")                           # downloads: <org>__<name>/<path>
WORK = os.environ.get("RL_WORK", "_work")
OUT = os.environ.get("RL_OUT", "rl")                           # <domain>/{train,panel}.jsonl
BENCH = os.environ.get("DECON_OUT", "decon")                   # output folder of stage 08
NPROC = workers()
STAGE = f"{WORK}/stage"                                        # per-source files of the first build
FIRST = f"{WORK}/first"                                        # first pools, before the removal list
BF_STAGE, CAND, FINAL = f"{WORK}/backfill/stage", f"{WORK}/backfill/cand", f"{WORK}/backfill/final"
UKEYS_FIRST = f"{OUT}/rl_ukeys.pre_backfill.npy"               # keys of the first pools, built here
UKEYS_RELEASE = DATA / "common/rl_ukeys.npy"                   # keys of the first pools and the backfill, pinned
DOMAINS = ("math", "code", "if", "agentic")
MAX_PROMPT_TOK = 3072
RECIPE = recipe(STAGE_DIR)
PANEL_N = RECIPE["panel_per_domain"]
CHUNK = 2000                                                   # rows or texts that are tokenized at once, to bound the memory


def run_jobs(fn, jobs, nproc=NPROC):
    """yield fn(*args) for each tuple in jobs, in order of completion. Raises when a worker fails or is killed, for example for lack of memory.
    The workers are forked, because those of decon.py read an index that the parent process built."""
    with ProcessPoolExecutor(min(len(jobs), nproc), mp_context=multiprocessing.get_context("fork")) as ex:
        futures = [ex.submit(fn, *args) for args in jobs]
        try:
            for f in as_completed(futures): yield f.result()
        except BaseException: ex.shutdown(wait=False, cancel_futures=True); raise


def chunks(it, n=CHUNK):
    it = iter(it)
    while block := list(itertools.islice(it, n)): yield block


def h64(s): return int.from_bytes(hashlib.blake2b(str(s).encode("utf-8", "replace"), digest_size=8).digest(), "little")


def norm_text(s):
    """form used for deduplication: lowercase words and digits with single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def jl_write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"; n = 0
    with open(tmp, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    os.replace(tmp, path); return n


def jl_read(path):
    with open(path) as f:
        for l in f:
            if l.strip(): yield json.loads(l)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def save_ukeys(keys, path):
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, np.array(sorted(keys), dtype=np.uint64))
