"""Command lines of the two download scripts. Offline: a download attempt fails the test."""
import os
import runpy
import sys
import urllib.request

import pytest

from eval import data


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a download was started")

    monkeypatch.setattr(data, "fetch", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setenv("EVAL_DATA", str(tmp_path))


@pytest.mark.parametrize("args, code", [(["--help"], 0), (["nope"], 2), (["niah8k", "nope"], 2)])
def test_data_arguments(tmp_path, capsys, args, code):
    with pytest.raises(SystemExit) as stop:
        data.main(args)
    out = capsys.readouterr()
    assert stop.value.code == code and "bfcl_parallel" in out.out + out.err
    assert not os.listdir(tmp_path)


def test_data_writes_the_named_tasks(tmp_path):
    data.main(["niah8k", "niah32k"])
    assert sorted(os.listdir(tmp_path)) == ["niah32k.jsonl", "niah8k.jsonl"]
    assert len(data.read_jsonl(tmp_path / "niah8k.jsonl")) == 50


def test_data_without_arguments_builds_every_task(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "BUILDERS", dict(a=lambda: [{}], b=lambda: [{}, {}]))
    monkeypatch.setattr(data, "EXPECTED", dict(a=1, b=2))
    data.main([])
    assert sorted(os.listdir(tmp_path)) == ["a.jsonl", "b.jsonl"]


@pytest.mark.parametrize("args, code", [(["--help"], 0), (["nope"], 2)])
def test_workplace_arguments(monkeypatch, capsys, args, code):
    monkeypatch.setattr(sys, "argv", ["workplace", *args])
    monkeypatch.delitem(sys.modules, "eval.workplace", raising=False)
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("eval.workplace", run_name="__main__")
    out = capsys.readouterr()
    assert stop.value.code == code and "usage" in out.out + out.err
