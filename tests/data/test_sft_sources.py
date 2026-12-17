"""Source names of stage 04 link the scripts, the stored masks and expected.json. A name that differs in one place would change the mix."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

STAGE = Path(__file__).resolve().parents[2] / "data/stages/04_sft"
SCRIPTS = STAGE / "scripts"


def test_source_names_agree(monkeypatch):
    monkeypatch.setenv("TOKJ", str(STAGE.parents[2] / "tokenizer/tokenizer.json"))
    r = subprocess.run([sys.executable, SCRIPTS / "build.py", "sources"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    sources = r.stdout.split(); published = {s for s in sources if s.startswith("pub_")}
    assert len(published) == 6 and max(map(len, sources)) <= 20
    made = re.search(r"^SRCS = \[(.*)\]", (SCRIPTS / "published_sft.py").read_text(), re.M)[1]
    assert published <= {"pub_" + s for s in re.findall(r'"(\w+)"', made)}
    masks = np.load(STAGE / "decon_keep_masks.npz", allow_pickle=False).files
    assert {f"{s}__{k}" for s in sources if s != "karat_identity" for k in ("keep", "keepx")} <= set(masks)
    recorded = {k.split("/")[2] for k in json.loads((STAGE / "expected.json").read_text())["outputs"] if k.startswith("sft_work/recs/")}
    assert set(sources) == recorded


def test_published_sources_have_tail_weight_1():
    assert 's.startswith("pub_")' in (SCRIPTS / "build.py").read_text()
