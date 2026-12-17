#!/usr/bin/env python
"""Populate $HF_HOME/datasets with the benchmark datasets decon_rules.load_choices() reads OFFLINE (wrong-answer options for rule quiz_page),
at the revisions the release build's cache held.
The revisions are hf_revisions_aux of sources.lock.json. The one of cais/mmlu has been the repo head since 2024-03-08, so the build read it too.
load_choices lists every cached cais___mmlu config dir, so all subject configs (minus all / auxiliary_train) are fetched.
usage: HF_HOME=<dir> python prefetch_choices.py"""
import json, os
import datasets
from datasets import get_dataset_config_names
REPOS = ("sciq", "allenai/ai2_arc", "openbookqa", "baber/piqa", "Rowan/hellaswag", "cais/mmlu")
LOCK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources.lock.json")))["hf_revisions_aux"]; REV = {r: LOCK[r] for r in REPOS}
L = lambda p, *a, **k: datasets.load_dataset(p, *a, revision=REV[p], **k)
L("sciq", split="test"); L("allenai/ai2_arc", "ARC-Easy", split="test"); L("allenai/ai2_arc", "ARC-Challenge", split="test")
L("openbookqa", "main", split="test"); L("baber/piqa", split="validation"); L("Rowan/hellaswag", split="validation")
for c in get_dataset_config_names("cais/mmlu", revision=REV["cais/mmlu"]):
    if c not in ("all", "auxiliary_train"): L("cais/mmlu", c, split="test")
print("prefetch done", REV)
