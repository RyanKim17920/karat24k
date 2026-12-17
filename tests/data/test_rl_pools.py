"""data/stages/07_rl_pools: chunked rendering gives the same files as rendering at once, a killed worker raises, and the pinned key file is the recorded one."""
import hashlib
import json
import os
import signal
import sys
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "data/stages/07_rl_pools/scripts"


@pytest.fixture()
def stage(monkeypatch):
    """the modules common and finalize of stage 07. Other stages have modules with the same names, so they are forgotten afterwards."""
    before = set(sys.modules); monkeypatch.setattr(sys, "path", [str(SCRIPTS), str(REPO), *sys.path])
    for name in ("common", "finalize", "decon", "backfill"): monkeypatch.delitem(sys.modules, name, raising=False)
    import common, finalize
    yield common, finalize
    for name in set(sys.modules) - before:
        if str(SCRIPTS) in str(getattr(sys.modules[name], "__file__", "")): del sys.modules[name]


def row(i, text):
    return dict(src="s", rid=str(i), domain="math", ukey=i, messages=[dict(role="user", content=text)], reasoning="off" if i % 2 else "on", answer="1", meta={})


def test_chunks_do_not_change_the_rendered_file(stage, tmp_path):
    common, finalize = stage
    rows = [row(i, "word " * (5000 if i == 4 else i + 1)) for i in range(11)]; files = []
    for n in (1, 3, 11, 2000):
        d = tmp_path / str(n); common.jl_write(f"{d}/s.jsonl", rows)
        finalize.chunks = lambda it, n=n: common.chunks(it, n)
        finalize.prep_one("s", str(d)); files.append(((d / "s.prep.jsonl").read_bytes(), json.loads((d / "s.prep.stats.json").read_text())))
    assert all(f == files[0] for f in files)
    assert files[0][1] == {"in": 11, "drop_prompt_gt_3072": 1, "kept": 10}


def test_chunks_keep_every_item(stage):
    common, _ = stage
    assert list(common.chunks(range(5), 2)) == [[0, 1], [2, 3], [4]] and list(common.chunks([], 2)) == []


def test_math_answers_of_the_backfill(stage):
    """runs the answer filter with the reward function that the trainer uses"""
    pytest.importorskip("math_verify"); pytest.importorskip("pyarrow")
    import backfill
    cases = {"1/2": None, "\\boxed{7}": None, "$3$": None, "": "answer_empty", "B": "answer_multiple_choice", "yes": "answer_binary", "1; 2": "answer_multi_part"}
    for answer, want in cases.items():
        item = row(0, "What is x?"); item["answer"] = answer; assert backfill.math_check(item) == want, answer
    item = row(0, "Prove that x = 1."); assert backfill.math_check(item) == "proof"


def double(x): return 2 * x
def die(x): os.kill(os.getpid(), signal.SIGKILL)
def fail(x): raise ValueError(x)


def test_jobs_return_results_and_report_dead_workers(stage):
    common, _ = stage
    assert sorted(common.run_jobs(double, [(1,), (2,), (3,)], 2)) == [2, 4, 6]
    with pytest.raises(BrokenProcessPool): list(common.run_jobs(die, [(1,), (2,)], 2))
    with pytest.raises(ValueError): list(common.run_jobs(fail, [(1,)], 1))


def test_pinned_first_keys():
    """stage 04 reads this file. It must be the output of stage 07 and a part of the keys of all RL prompts."""
    path = REPO / "data/common/rl_ukeys.pre_backfill.npy"; e = json.loads((REPO / "data/stages/07_rl_pools/expected.json").read_text())["outputs"][path.name]
    assert (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()) == (e["bytes"], e["sha256"])
    first, release = np.load(path), np.load(REPO / "data/common/rl_ukeys.npy")
    assert len(first) == 223372 and np.isin(first, release).all()
