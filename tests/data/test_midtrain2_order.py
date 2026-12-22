"""Stage 03 takes the pool numbers and the random draws from the sorted pool names. A rename that moves a pool changes every file of the mix."""
import hashlib
import json
from pathlib import Path

import pytest

INPUTS = Path(__file__).resolve().parents[2] / "data/stages/03_midtrain2/inputs"
# sha256 of [tokens, max_epochs, block] per pool in sorted order, without the names
ORDER = {1: "780d6dda7e73c2b29194c9f1d41e0e92e6903ed669ee2abb269204974c5b51fe", 2: "d48e6e9e7fe66e8566ff133c8a92608201b7f71063fe1268e3c86ae91d9dbaa8"}


def composition(stage): return json.loads((INPUTS / f"composition_s{stage}.json").read_text())


@pytest.mark.parametrize("stage", [1, 2])
def test_sorted_pool_order_is_the_recorded_one(stage):
    C = composition(stage)
    rows = [(round(C["pools"][n]["tokens"]), C["pools"][n]["max_epochs"], C["blocks"].get(n)) for n in sorted(C["pools"])]
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == ORDER[stage]


def test_every_removal_file_and_holdout_name_is_a_pool():
    """A removal file under a wrong name would be skipped without an error."""
    pools = set(json.loads((INPUTS.parent / "sources.lock.json").read_text())["pools"])
    used = {n.split("@")[0] for s in (1, 2) for n in composition(s)["pools"]}
    held = {n.split("@")[0] for m in "ab" for n in json.loads((INPUTS / f"holdout_mix_{m}/pools.json").read_text())}
    files = {f.name.split(".")[0] for f in INPUTS.rglob("*.npy")}
    assert used == pools and files <= pools and held <= pools
