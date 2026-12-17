"""Stage 03 must stop when a removal file of a pool is missing. Skipping it would put removed documents back into the mix."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data/stages/03_midtrain2/scripts"))
import assemble  # noqa: E402

POOL = "k_code_stackedu"   # a pool with several removal files


def write_removals(pools, names):
    d = pools / POOL / "removals"; d.mkdir(parents=True)
    for i, f in enumerate(names): np.save(d / f, np.array([i, 100]))


def test_all_listed_files_are_applied(tmp_path):
    names = assemble.POOL_REMOVALS[POOL]; write_removals(tmp_path, names)
    assert assemble.removed(tmp_path, POOL + "@long", []).tolist() == [*range(len(names)), 100]


def test_missing_file_stops_with_its_name(tmp_path):
    *there, gone = assemble.POOL_REMOVALS[POOL]; write_removals(tmp_path, there)
    with pytest.raises(SystemExit, match=f"{POOL}.*{gone}"): assemble.removed(tmp_path, POOL, [])


def test_pool_without_removal_files_is_allowed(tmp_path):
    assert assemble.POOL_REMOVALS["p_pretrain_chunks"] == [] and len(assemble.removed(tmp_path, "p_pretrain_chunks", [])) == 0
