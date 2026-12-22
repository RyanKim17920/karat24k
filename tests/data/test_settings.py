"""data/common/settings.sh and settings.py: one set of defaults and token ids for the shell and the Python scripts."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
COMMON = REPO / "data/common"


def load(expr, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("GOLDEN_DATA", "GOLDEN_REPO", "NPROC")}; e.update(env)
    code = f"import sys; sys.path.insert(0, {str(COMMON)!r}); import json, settings as S; print(json.dumps({expr}))"
    return json.loads(subprocess.check_output([sys.executable, "-B", "-c", code], env=e, text=True))


def test_token_ids_match_the_tokenizer():
    ids = {t["content"]: t["id"] for t in json.loads((REPO / "tokenizer/tokenizer.json").read_text())["added_tokens"]}
    want = [ids[t] for t in ("<|endoftext|>", "<|bos|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>")]
    assert load("[S.EOS, S.BOS, S.PAD, S.SYSTEM, S.USER, S.ASSISTANT, S.THINK, S.END_THINK]") == want
    assert load("S.VOCAB") == max(ids.values()) + 1


def test_the_shell_reads_the_same_values():
    values = load("S.DEFAULTS"); script = f". {COMMON}/settings.sh; " + "; ".join(f'echo "${k}"' for k in values)
    assert subprocess.check_output(["bash", "-euc", script], text=True).splitlines() == list(values.values())


def test_environment_variables_replace_the_defaults():
    expr = "[S.GOLDEN_DATA, S.GOLDEN_REPO, S.workers(), S.workers('DEFAULT_WORKERS_SCAN')]"
    assert load(expr) == ["./data_cache", str(REPO), 8, 24]
    assert load(expr, GOLDEN_DATA="/d", GOLDEN_REPO="/r", NPROC="3") == ["/d", "/r", 3, 3]


def test_worker_counts_that_fix_the_document_order():
    """another number changes the order of the documents in the pools and in the base build"""
    assert load("[S.DEFAULTS['POOL_WORKERS'], S.DEFAULTS['PREP_WORKERS']]") == ["32", "16"]


@pytest.mark.parametrize("pattern", [r"(?<![<>])= ?(50256|3275[2-9])\b", r"[\"']NPROC[\"'], *[\"']\d", r"NPROC:-\d", r"data_cache['\"}]"])
def test_no_script_repeats_a_setting(pattern):
    files = [p for d in ("data", "tokenizer") for e in ("*.py", "*.sh") for p in (REPO / d).rglob(e) if p.parent != COMMON]
    assert len(files) > 100 and [str(p) for p in files if re.search(pattern, p.read_text())] == []
