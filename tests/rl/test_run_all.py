"""scripts/run_all.sh with stub stages: which stages it starts, skips and stops at."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
STAGE = """#!/usr/bin/env bash
out=$RUN_DIR/$(basename "$0" .sh)
mkdir -p "$out"
echo "$(basename "$0" .sh)" >> "$RUN_DIR/started"
[ -f "$out/STOPPED" ] && exit 3
touch "$out/final.pt"
"""


@pytest.fixture
def run_all(tmp_path, monkeypatch):
    """Returns a function that runs the chain from rl_joint to rl_math. -> (exit code, stages that were started)"""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(ROOT / "scripts" / "run_all.sh", scripts)
    for stage in ("rl_joint", "rl_math"):
        (scripts / f"{stage}.sh").write_text(STAGE)
        (scripts / f"{stage}.sh").chmod(0o755)
    for name, value in (("DATA_DIR", str(tmp_path)), ("RUN_DIR", str(tmp_path)), ("NODE_RANK", "0")):
        monkeypatch.setenv(name, value)

    def run():
        (tmp_path / "started").write_text("")
        r = subprocess.run(["bash", str(scripts / "run_all.sh"), "--from", "rl_joint", "--to", "rl_math"], timeout=60)
        return r.returncode, (tmp_path / "started").read_text().split()
    return run


def test_finished_stages_are_skipped(run_all):
    assert run_all() == (0, ["rl_joint", "rl_math"])
    assert run_all() == (0, [])


def test_a_stage_that_a_stop_rule_ended_is_not_skipped(run_all, tmp_path):
    """final.pt is also written when a stop rule ends a run early. The chain must not go on from it until STOPPED is deleted."""
    folder = tmp_path / "rl_joint"
    folder.mkdir()
    (folder / "final.pt").touch()
    (folder / "STOPPED").write_text("stop rule")
    assert run_all() == (3, ["rl_joint"])
    (folder / "STOPPED").unlink()
    assert run_all() == (0, ["rl_math"])
