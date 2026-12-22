#!/usr/bin/env python
"""Run data/pipeline/pool.py with every Hugging Face access pinned to the commits in sources.lock.json (pin/sitecustomize.py).
  python pool_pinned.py <stage> <source> [pool.py args...]
Same as `PYTHONPATH=data/stages/01_pretrain/pin python data/pipeline/pool.py ...`. Nothing in pool.py changes (file order, rng seeds,
filters, tokenisation, buckets); only the revision is made explicit and each downloaded file's sha256 is checked against the lock.
Environment: GOLDEN_DATA must contain base_build/{hq_pretrain,midtrain,decay,hq_pretrain_ext,midtrain_ext,ext_work}/ (file lists of the base build and its extension, used to
order files; file_lists/ next to this script has the ones the two sample pools need) and POOL_ROOT = output root (pools/ and _dl/ are created under it)."""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, f"{HERE}/pin"); import sitecustomize as _pin  # noqa: F401  (applies the pins; idempotent if already on PYTHONPATH)
if os.path.dirname(_pin.__file__) != f"{HERE}/pin":
    import importlib.util; s = importlib.util.spec_from_file_location("_karat_pin", f"{HERE}/pin/sitecustomize.py"); s.loader.exec_module(importlib.util.module_from_spec(s))
sys.path.insert(0, f"{REPO}/data/base"); sys.path.insert(0, f"{REPO}/data/pipeline")
sys.argv = [f"{REPO}/data/pipeline/pool.py"] + sys.argv[1:]
runpy.run_path(f"{REPO}/data/pipeline/pool.py", run_name="__main__")
