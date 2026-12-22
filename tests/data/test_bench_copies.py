"""Three scripts that build benchmark tables exist twice. The copies in data/contam and data/pipeline load the datasets under their short names,
because later steps read that cache offline, and write to $GOLDEN_DATA. The copies of stage 08 load pinned revisions and write to $DECON_OUT.
The items and the n-gram rules must stay the same, so only lines about loading and paths may differ."""
import ast
import difflib
import re
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "data"
LOADING = re.compile(r"\bpins\b|DECON_OUT|GOLDEN_DATA|GOLDEN_REPO|HF_DATASETS_OFFLINE|HF_HOME|^import os, pickle, re(, sys)?$|^OUT = |sys\.path\.insert|load_dataset\(path|cfgs|os\.listdir\(root\)")


def code_lines(path):
    """the lines of a script without its docstring"""
    text = path.read_text(); doc = ast.parse(text).body[0]
    return [line.strip() for line in text.splitlines()[doc.end_lineno:] if line.strip()]


@pytest.mark.parametrize("name", ["contam/build_bench.py", "pipeline/bench_code.py", "pipeline/bench_math.py"])
def test_the_copies_differ_only_in_loading_and_paths(name):
    a, b = code_lines(DATA / name), code_lines(DATA / "stages/08_decon/scripts" / Path(name).name)
    changed = [line[2:] for line in difflib.ndiff(a, b) if line[:2] in ("- ", "+ ")]
    assert changed and [line for line in changed if not LOADING.search(line)] == []
