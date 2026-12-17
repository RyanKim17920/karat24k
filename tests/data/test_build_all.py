"""data/build_all.sh: order of the steps, early stops, and agreement with the folders that configs/ read."""
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ORDER = ["01_pretrain/download.sh", "08_decon", "02_midtrain1", "03_midtrain2", "07_rl_pools", "05_agentic_sim", "04_sft", "07_rl_pools", "06_environments"]


def build_all(tmp_path, *steps, dry_run=0):
    cmd = ["env", "-u", "POOLS", "-u", "PREP_SFT", "-u", "GOLDEN_DATA", f"DATA_DIR={tmp_path / 'data'}", f"DRY_RUN={dry_run}"]
    return subprocess.run([*cmd, "bash", str(REPO / "data/build_all.sh"), *steps], capture_output=True, text=True)


def test_dry_run_prints_every_stage_in_order_and_writes_nothing(tmp_path):
    r = build_all(tmp_path, dry_run=1)
    scripts = re.findall(r"bash data/stages/(\S+)", r.stdout)
    assert r.returncode == 0 and [s.removesuffix("/build.sh") for s in scripts] == ORDER
    assert all((REPO / "data/stages" / s).is_file() for s in scripts) and not (tmp_path / "data").exists()


def test_stops_before_the_first_step(tmp_path):
    assert build_all(tmp_path, "pretrain", "nonsense").returncode == 64
    r = build_all(tmp_path, "pretrain", "midtrain2")
    assert r.returncode == 3 and "POOLS" in r.stderr and "===" not in r.stdout
    r = build_all(tmp_path, "sft")
    assert r.returncode == 3 and "PREP_SFT" in r.stderr


def test_stages_write_the_folders_that_the_configs_read():
    """Every token file of configs/*.toml lies in a folder that data/README.md lists and that a stage script names."""
    table = (REPO / "data/README.md").read_text()
    scripts = "".join(p.read_text() for p in (REPO / "data/stages").glob("*/*.sh"))
    files = {f for c in (REPO / "configs").glob("*.toml") for f in re.findall(r'^(?:mask_)?file = "(.+)"', c.read_text(), re.M)}
    assert len(files) >= 9
    for folder in {f.split("/")[0] for f in files}:
        assert f"`{folder}/" in table and f"$DATA_DIR/{folder}" in scripts, folder
