"""Pinned public upstreams of the benchmark tables, read from sources.lock.json.
Every revision below equals the repo's `main` at build time (2026-11-28 to 2026-12-08). The rebuild described in README.md confirmed them."""
import json, os

SRC = os.environ.get("DECON_SRC", "./_src")          # fresh downloads land here
HF = f"{SRC}/hf"                                     # raw files: <HF>/<org>__<name>/<path>
GIT = f"{SRC}/git"

LOCK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sources.lock.json")))
# datasets.load_dataset(repo, config, split, revision=...) -- Parquet revisions, because datasets 4 cannot run loading scripts
DS = {x["repo"]: x["revision"] for x in LOCK["hf_datasets_load"]}
# short names used by the build scripts -> full repo ids
ALIAS = {"sciq": "allenai/sciq", "openbookqa": "allenai/openbookqa", "winogrande": "allenai/winogrande", "super_glue": "aps/super_glue",
         "social_i_qa": "allenai/social_i_qa", "gsm8k": "openai/gsm8k"}

# raw files via hf_hub_download(repo, file, revision) -> <HF>/<org>__<name>/<file>
FILES = {x["repo"]: (x["revision"], x["files"]) for x in LOCK["hf_files"]}

# git sources (sparse) -> <GIT>/<dir>. The BFCL v3 files are the tree of the PARENT (^) of the last commit that touched BFCL_v3_simple.json,
# path filter BFCL_v3|multi_turn_func_doc|possible_answer
GITS = {x["dir"]: (x["url"], x["commit"], x["paths"]) for x in LOCK["git"]}
LCB_KEEP = ("question_title", "question_content", "platform", "question_id", "contest_id", "contest_date", "starter_code", "difficulty")


def hfdir(repo): return f"{HF}/{repo.replace('/', '__')}"


def load(path, name=None, split=None):
    """drop-in for datasets.load_dataset(path, name, split=split) at the pinned revision"""
    repo = ALIAS.get(path, path)
    return _LD(repo, name, split=split, revision=DS[repo])


try:
    import datasets as _datasets
    _LD = _datasets.load_dataset   # the original, because some build scripts replace datasets.load_dataset with load()
except ImportError:
    _LD = None
