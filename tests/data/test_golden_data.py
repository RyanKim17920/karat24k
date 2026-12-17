"""Files of the published data land where the stage scripts read them. A fake huggingface_hub writes the files, nothing is downloaded."""

import os
import pathlib
import subprocess
import sys

STAGES = pathlib.Path(__file__).parents[2] / "data/stages"
FAKE_HUB = """
import json, os
def hf_hub_download(repo, name, repo_type, revision, local_dir):
    path = os.path.join(local_dir, name); os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f: json.dump([repo, name, repo_type, revision], f)
    return path
"""


def run(tmp_path, script, **extra):
    hub = tmp_path / "hub"
    hub.mkdir()
    (hub / "huggingface_hub.py").write_text(FAKE_HUB)
    env = dict(os.environ, PYTHONPATH=str(hub), PY=sys.executable, DATA_DIR=str(tmp_path / "data"), **extra)
    return subprocess.run(["bash", str(STAGES / script)], env=env, capture_output=True, text=True)


def test_pretrain_download(tmp_path):
    r = run(tmp_path, "01_pretrain/download.sh")
    assert r.returncode == 2 and "all_match" in r.stdout, r.stderr  # the fake files fail the hash check, which is the last step
    for name in ("train.bin", "val.bin"):
        assert f'"pretrain/{name}"' in (tmp_path / "data/pretrain" / name).read_text()


def test_midtrain1_base(tmp_path):
    r = run(tmp_path, "02_midtrain1/build.sh")
    assert r.returncode == 2 and '"midtrain/train.bin": {' in r.stdout and '"match": false' in r.stdout, r.stderr  # the file was found at the place of the check, with the fake content
    base = tmp_path / "data/_src/02_midtrain1/golden-data"
    names = ("train.bin", "train_docsrc.npy", "val.bin", "val_docsrc.npy", "mix.json", "fim_map.json")
    assert {str(p.relative_to(base)) for p in base.rglob("*.*")} == {"tokenizer/tokenizer.json", *(f"midtrain/{n}" for n in names)}


def test_published_sft_set(tmp_path):
    (tmp_path / "prep").mkdir()
    r = run(tmp_path, "04_sft/build.sh", STEPS="published", PREP_SFT=str(tmp_path / "prep"))
    assert r.returncode == 2 and '"sft/train.bin": {' in r.stdout and '"match": false' in r.stdout, r.stderr
