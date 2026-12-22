"""parse.py of stage 04 stops when a download is missing, and reports the rows that it cannot read."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
STAGE = Path(__file__).resolve().parents[2] / "data/stages/04_sft"
FINANCE = "dl/nvidia__Nemotron-SFT-Agentic-Finance-v1/data/train.jsonl"
ROW = json.dumps(dict(uuid="1", messages=[dict(role="user", content="What is the price?"), dict(role="assistant", content="It is 12 dollars.")]))


@pytest.fixture
def parse(tmp_path, monkeypatch):
    def run(source):
        for k, v in dict(SFT_SRC=tmp_path, SFT_RECS=tmp_path / "recs", RL_UKEYS="", USED_IDS=tmp_path / "used.json", NPROC=1, TOKJ=STAGE.parents[2] / "tokenizer/tokenizer.json").items():
            monkeypatch.setenv(k, str(v))
        return subprocess.run([sys.executable, "-B", STAGE / "scripts/parse.py", source], capture_output=True, text=True, timeout=120)
    return run


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)


@pytest.mark.parametrize("source, missing", [("finance", 1), ("ukisai", 1), ("if_chat_v4", 2), ("sci_vendor", 10), ("glm52_think", 21)])
def test_a_missing_download_stops_the_parser(parse, source, missing):
    r = parse(source)
    assert r.returncode and source in r.stderr and f"missing downloads: {missing} " in r.stderr


def test_one_missing_part_of_a_source_is_enough_to_stop(parse, tmp_path):
    write(tmp_path / "ad/nvidia__Nemotron-SFT-Agentic-v4/data/tool_calling.jsonl", ROW)
    r = parse("agentic_v4")
    assert r.returncode and "missing downloads: 1 " in r.stderr and "knowledge_agent.jsonl" in r.stderr


@pytest.mark.parametrize("text, unreadable", [(f"{ROW}\n\n{ROW}\n", None), (f"{ROW}\n{{broken\n\n{ROW}\n", 1)])
def test_unreadable_rows_are_counted_and_printed(parse, tmp_path, text, unreadable):
    write(tmp_path / FINANCE, text)
    r = parse("finance"); assert r.returncode == 0, r.stderr
    counts = json.loads((tmp_path / "recs/finance/stats.json").read_text())["counts"]
    assert counts["kept"] == 2 and counts.get("unreadable_rows") == unreadable
    assert ("WARNING" in r.stdout) == bool(unreadable)
    assert len((tmp_path / "recs/finance/p000.jsonl").read_text().splitlines()) == 2


def test_unreadable_conversations_of_ukisai_are_counted(parse, tmp_path):
    pa = pytest.importorskip("pyarrow"); import pyarrow.parquet as pq
    path = tmp_path / "ad/ukisai__Qwen3.8-27B-multi-turn-agent-sft/qwen38-agent-sft-combined-100pct.parquet"; path.parent.mkdir(parents=True)
    good = repr(json.loads(ROW)["messages"])
    pq.write_table(pa.table(dict(conversations=["[broken", good, good], episode=["episode-0", "episode-0", "episode-1"], trial_name=["a", "b", "b"])), path)
    write(tmp_path / "used.json", "{}")
    r = parse("ukisai"); counts = json.loads((tmp_path / "recs/ukisai/stats.json").read_text())["counts"]
    assert counts["rows"] == 1 and counts["unreadable_rows"] == 1 and path.name in r.stdout
