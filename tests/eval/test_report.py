"""The release table must show only scores that exist."""
import json
import sys

import pytest

from eval import report


def scores(**tasks):
    return dict(tasks=tasks)


def rows(table):
    return {line.split(" | ")[0].strip("| "): [c.strip() for c in line.strip("|").split("|")[1:]] for line in table.splitlines()[2:]}


def test_values_and_standard_errors():
    karat = scores(gsm8k=dict(off=dict(n=1319, acc_strict=0.5), on=dict(n=1319, acc_strict=0.25)), bfcl4=dict(off=dict(n=9, overall_run=0.19)))
    base = scores(gsm8k=dict(chat=dict(n=1319, acc_strict=0.1)), niah32k=dict(chat=dict(na="context too short")))
    got = rows(report.table([("Karat", karat), ("Base", base)]))
    assert got == {
        "GSM8K, reasoning off": ["0.500 ±0.014", "0.100 ±0.008"],
        "GSM8K, reasoning on": ["0.250 ±0.012", ""],  # the one mode of a baseline never fills the reasoning-on row
        "Needle, 32k": ["", "N/A"],
        "BFCL v4, overall without web search": ["0.190", ""],
    }


def test_missing_scores_stay_missing():
    partial = dict(n=9, overall_run_partial=0.3, non_live=0.4, memory=None)
    got = rows(report.table([("a", scores(bfcl4=dict(off=partial), ifeval=dict(off=dict(n=541, avg4=0.4))))]))
    assert got == {"IFEval, mean of 4": ["0.400 ±0.021"], "BFCL v4, non-live": ["0.400"]}
    assert rows(report.table([("a", scores())])) == {}


def test_zero_is_a_score():
    assert rows(report.table([("a", scores(bfcl4=dict(chat=dict(n=9, multi_turn=0.0))))])) == {"BFCL v4, multi-turn": ["0.000"]}


def test_limited_runs_are_marked():
    tasks = dict(mmlu=dict(off=dict(n=100, acc=0.5)), bfcl4=dict(off=dict(n=36, limit=2, live=0.5)))
    assert rows(report.table([("a", scores(**tasks))])) == {"MMLU": ["0.500 ±0.050 (n=100)"], "BFCL v4, live": ["0.500 (limited)"]}


def test_every_row_has_a_known_size():
    assert {task for _, task, _, _, with_se in report.ROWS if with_se} == set(report.FULL_SIZE)


def test_command_line(tmp_path, monkeypatch, capsys):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "scores.json").write_text(json.dumps(scores(mmlu=dict(off=dict(n=14042, acc=0.362)))))
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path / "run")])
    report.main()
    assert capsys.readouterr().out == "| metric | run |\n|---|---|\n| MMLU | 0.362 ±0.004 |\n"
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path / "run"), "--names", "a,b"])
    with pytest.raises(SystemExit):
        report.main()
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path)])  # a folder without scores.json is an error, not an empty column
    with pytest.raises(FileNotFoundError):
        report.main()
