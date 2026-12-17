"""The seeds of pool.py and merge.py fix the document order of the pools, so the numbers must not follow a rename of a stage."""
import json
import re
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"


def test_stage_seeds_are_the_recorded_numbers():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import json, common; print(json.dumps(common.STAGE_SEED))")
    seeds = json.loads(subprocess.run([sys.executable, "-c", code, DATA / "pipeline"], capture_output=True, text=True, check=True).stdout)
    assert sorted(seeds.values()) == [856, 869, 1159, 1425] and seeds["pretrain"] == 869 and seeds["midtrain"] == 856 and seeds["midtrain_mc"] == 1159
    stages = set(re.findall(r'^ORDER\["(\w+)"\]', (DATA / "pipeline/merge.py").read_text(), re.M)) | {"pretrain"}
    assert set(seeds) == stages
    assert "ord, stage" not in (DATA / "pipeline/merge.py").read_text() and "a.stage + a.source" not in (DATA / "pipeline/pool.py").read_text()


def test_pool_check_reports_a_file_without_a_hash(tmp_path):
    import numpy as np
    script = DATA / "stages/02_midtrain1/scripts/check_pools.py"; pool = tmp_path / "agentic_all"; pool.mkdir()
    np.savez(pool / "index.npz", ntok=np.zeros(2))
    (tmp_path / "e.json").write_text(json.dumps(dict(intermediates=dict(agentic_all={"index.npz": dict(docs=2), "records.jsonl": dict(note="no recorded hash")}))))
    run = lambda: subprocess.run([sys.executable, script, tmp_path / "e.json", tmp_path, "--merged"], capture_output=True, text=True)
    assert run().returncode == 1   # missing
    (pool / "records.jsonl").write_text("{}\n"); r = run()
    assert r.returncode == 0 and "NOTE agentic_all records.jsonl no recorded hash" in r.stdout
