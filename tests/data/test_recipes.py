"""Every recipe.json is read by its stage, has no unused value, and names the sources that the scripts know. A wrong name in a table that is
read with a default would change the data without an error."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
FOLDERS = sorted(p.parent for d in (DATA, REPO / "tokenizer") for p in d.rglob("recipe.json"))


def load(folder): return json.loads((DATA / folder / "recipe.json").read_text())


def source_keys(script, table):
    """the names of a table of the form  <table> = { ... "name": ...  that starts at the beginning of a line"""
    body = (DATA / script).read_text().split(f"\n{table} = ", 1)[1]
    return set(re.findall(r'^ {4}"(\w+)": dict\(', body.split("\n}\n", 1)[0], re.M))


def test_the_expected_stages_have_a_recipe():
    assert [p.relative_to(REPO).as_posix() for p in FOLDERS] == [
        "data/base", "data/pipeline", "data/stages/02_midtrain1", "data/stages/04_sft", "data/stages/05_agentic_sim", "data/stages/06_environments",
        "data/stages/07_rl_pools", "tokenizer"]


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: p.name)
def test_every_section_is_used(folder):
    text = "\n".join(p.read_text() for e in ("*.py", "*.sh") for p in folder.rglob(e)) + (DATA / "build_stage0.sh").read_text()
    recipe = json.loads((folder / "recipe.json").read_text()); assert recipe.pop("note")
    assert [k for k in recipe if not re.search(rf"\b{k}\b", text)] == []


@pytest.mark.parametrize("keys", [["seeds"], ["sources", "no_such_source"]])
def test_the_shell_stops_at_a_missing_key(keys):
    """build.sh assigns these values one by one, so that set -e sees the failure"""
    script = f'set -euo pipefail; recipe() {{ {sys.executable} {DATA}/common/json_value.py {DATA}/stages/04_sft/recipe.json "$@"; }}; X=$(recipe {" ".join(keys)}); echo reached'
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert r.returncode and "KeyError" in r.stderr and not r.stdout


def test_sft_names():
    R = load("stages/04_sft"); parsed = source_keys("stages/04_sft/scripts/parse.py", "S"); sources = R["sources"]; S = R["select"]; P = R["parse"]
    names = P["before_rl_keys"] + P["after_rl_keys"]
    assert len(names) == len(set(names)) and set(names) == parsed == set(P["token_cap"])
    assert set(sources) == parsed | {n for n in sources if n.startswith("pub_")} | {"karat_identity"}
    assert set(S["answers_per_prompt"]["source"]) <= set(sources) and set(S["tail_weight"]["block"]) <= {s["block"] for s in sources.values()}
    assert {s["policy"] for s in sources.values()} <= {"given", "on", "off", "on_pairoff", "off_pairon", "mix50", "mix40"}
    assert isinstance(R["rebalance"]["replay_start_token"], int)   # it goes into an HTTP range


def test_rl_pool_names():
    """finalize.py and backfill.py look every source up, so a missing cap stops the build"""
    R = load("stages/07_rl_pools"); code = "import sys, json; sys.path.insert(0, sys.argv[1]); import {0}; print(json.dumps([s for v in {0}.ORDER.values() for s in v]))"
    order = lambda m: set(json.loads(subprocess.run([sys.executable, "-B", "-c", code.format(m), DATA / "stages/07_rl_pools/scripts"], capture_output=True, text=True, check=True).stdout))
    assert set(R["first"]["cap"]) == order("finalize") and set(R["backfill"]["cap"]) == order("backfill") >= set(R["backfill"]["unvalidated_cap"])


def test_midtrain1_sources_are_known():
    names = load("stages/02_midtrain1")["sources"]; locked = json.loads((DATA / "stages/02_midtrain1/sources.lock.json").read_text())["sources"]
    assert set(names) == (set(locked) if isinstance(locked, dict) else {s["name"] for s in locked})
