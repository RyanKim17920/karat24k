"""A command that a model writes wrongly gives an error result and does not stop the episode."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy"); pytest.importorskip("tokenizers")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agentic_sim.episode import build_sim  # noqa: E402


@pytest.mark.parametrize("command", ["", "ls /none", "cat", "mkdir", "write", "append /x", "mv /x", "wc", "rm", "grep x", "find", "nope", "'"])
def test_wrong_shell_commands_give_an_error(command):
    sim = build_sim([["shell", 1, 0]]); before = sim.canon()
    result, changed = sim.call(sim.name_of("shell", "run"), {"command": command})
    assert "error" in result and not changed and sim.canon() == before
