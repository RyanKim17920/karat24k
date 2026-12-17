import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "data/check_outputs.py"
GOOD = dict(bytes=1, sha256=hashlib.sha256(b"a").hexdigest())


@pytest.mark.parametrize("entry, text, code", [(GOOD, "a", 0), (GOOD, "b", 2), (GOOD, None, 2), ({"note": "none kept"}, "b", 0), ({"note": "none kept"}, None, 2),
                                                ({"bytes": 1}, "b", 0), ({"bytes": 2}, "b", 2)])
def test_a_file_without_a_recorded_hash_is_named(tmp_path, entry, text, code):
    if text: (tmp_path / "f").write_text(text)
    (tmp_path / "e.json").write_text(json.dumps({"outputs": {"f": entry}}))
    r = subprocess.run([sys.executable, SCRIPT, tmp_path, tmp_path / "e.json"], capture_output=True, text=True)
    assert r.returncode == code and ("f: no recorded hash" in r.stderr) == ("sha256" not in entry and text is not None)


def entries(node, path=""):
    for k, v in node.items() if isinstance(node, dict) else ():
        if isinstance(v, dict) and ("bytes" in v or "note" in v) and "docs" not in v: yield f"{path}{k}", v
        else: yield from entries(v, f"{path}{k}/")


def test_files_without_a_hash_say_so_and_are_known():
    stages = SCRIPT.parent / "stages"; bare = set()
    for f in stages.glob("*/expected*.json"):
        for name, e in entries(json.loads(f.read_text())):
            if "sha256" not in e and "." in name.split("/")[-1] and not e.get("note", "").startswith("identical to"):
                assert e.get("note", "").startswith("no recorded hash"), (f, name, e); bare.add(f"{f.parent.name}:{name}")
    sft = {f"04_sft:outputs/sft_work/recs/pub_{s}/p000.jsonl" for s in ("numina_sft", "oci", "omi2", "omr_sft", "st2_instruct", "st2_think")}
    rl = {f"07_rl_pools:outputs/{p}" for p in ("math/train.jsonl", "first/math/train.jsonl", "first/math/panel.jsonl")}
    assert bare == sft | rl | {"02_midtrain1:intermediates/agentic_all/records.jsonl"}


def test_a_section_of_a_lock_file_can_be_checked(tmp_path):
    (tmp_path / "f").write_text("a"); (tmp_path / "g").write_text("b")
    (tmp_path / "lock.json").write_text(json.dumps({"base": {"files": [dict(GOOD, path="f"), dict(path="g", sha256=GOOD["sha256"])]}}))
    run = lambda *names: subprocess.run([sys.executable, SCRIPT, tmp_path, tmp_path / "lock.json", "base", *names], capture_output=True).returncode
    assert (run("f"), run("g"), run()) == (0, 2, 2)


def test_no_script_holds_a_hash_or_revision():
    """they are in the sources.lock.json and expected.json files. golden_data.py holds the one revision of the published data"""
    root = SCRIPT.parent; found = [p for e in ("*.py", "*.sh") for p in root.rglob(e) if re.search(r"(?<![0-9a-f])([0-9a-f]{64}|[0-9a-f]{40})(?![0-9a-f])", p.read_text())]
    assert found == [root / "common/golden_data.py"]
