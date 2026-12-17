"""Short CPU runs of train.py: all five stages in order, interruption and resume, the gate, and a different number of processes."""

import json
import os
import shutil
import socket
import subprocess
import sys

import pytest
import torch
from tiny_train import ROOT, STAGES, arguments, log, short_stage, to_toml, workspace

import train
from karat import checkpoint


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    """train.py trains on a GPU when it sees one, with torch.compile. There two runs without interruption already differ in most tensors,
    so the bit equality of a resume can only be checked on the CPU. A test with 2 processes would also ask for a second GPU.
    The CPU runs on one thread: with several, a resumed run can differ in the last bits from one without interruption.
    run_processes sets OMP_NUM_THREADS=1 for the same reason."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setenv("CUDA_VISIBLE_DEVICES", "")    # for the processes that run_processes starts
        yield
    torch.set_num_threads(threads)


def run(folder, config, runs, *extra):
    return train.run_stage(train.parse_args(arguments(folder, config, runs, *extra)))


def run_processes(folder, config, runs, world, *extra):
    """The same command in `world` processes that talk over gloo."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    common = dict(os.environ, WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), OMP_NUM_THREADS="1",
                  PYTHONPATH=str(ROOT))
    command = [sys.executable, str(ROOT / "train.py"), *arguments(folder, config, runs, *extra)]
    workers = [subprocess.Popen(command, env=dict(common, RANK=str(r), LOCAL_RANK=str(r)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True) for r in range(world)]
    outputs = [w.communicate(timeout=600)[0] for w in workers]
    codes = {w.returncode for w in workers}
    assert len(codes) == 1, outputs
    return codes.pop(), outputs


def losses(runs, name, kind="train"):
    """{step: row}. A resumed run may log a step twice, and then the last row counts."""
    return {row["step"]: row for row in log(runs, name) if row["kind"] == kind}


def tensors(tree, prefix=""):
    """Every tensor and number of a checkpoint, by path."""
    if isinstance(tree, dict):
        return {k: v for key, value in tree.items() for k, v in tensors(value, f"{prefix}/{key}").items()}
    if isinstance(tree, (list, tuple)):
        return {k: v for i, value in enumerate(tree) for k, v in tensors(value, f"{prefix}/{i}").items()}
    return {prefix: tree}


def assert_same_state(a, b):
    a, b = tensors(checkpoint.read(a)), tensors(checkpoint.read(b))
    assert a.keys() == b.keys()
    different = [k for k in a if not (torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k])]
    assert not different, different[:5]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """All five stages, each without interruption."""
    folder = tmp_path_factory.mktemp("karat")
    configs, runs = workspace(folder), folder / "runs"
    for name in STAGES:
        assert run(folder, configs[name], runs) == train.FINISHED
    return folder, configs, runs


def test_files_and_handover(reference):
    _, _, runs = reference
    for name in STAGES:
        out = runs / name
        assert (out / "final_full.pt").exists() and not (out / "rolling.pt").exists()
        assert (out / "final_ema.pt").exists() == (name != "pretrain")
        assert all(row["loss"] == row["loss"] for row in losses(runs, name).values())
    assert (runs / "pretrain" / "keep" / "step_0000004" / "full.pt").exists()
    states = {name: checkpoint.read(runs / name / "final_full.pt") for name in STAGES}
    has_loop = {name: any(k.startswith("loop.") for k in s["model"]) for name, s in states.items()}
    assert has_loop == dict(pretrain=False, midtrain1=False, midtrain2_s1=True, midtrain2_s2=True, sft=True)
    assert states["pretrain"]["caps"] is None and states["midtrain1"]["caps"]
    assert states["midtrain1"]["caps"] == states["midtrain2_s1"]["caps"] == states["sft"]["caps"]
    assert losses(runs, "pretrain")[7]["loss"] < losses(runs, "pretrain")[0]["loss"]


@pytest.mark.parametrize("name,stop", [("pretrain", 3), ("midtrain1", 5), ("midtrain2_s1", 2), ("midtrain2_s1", 3), ("midtrain2_s2", 5),
                                       ("sft", 4)])
def test_resume_is_exact(reference, tmp_path, name, stop):
    """Stop, start again, and compare every loss and every tensor of the final state with the uninterrupted run."""
    folder, configs, runs = reference
    previous = short_stage(name).get("init_from")
    if previous:
        shutil.copytree(runs / previous, tmp_path / previous)
    assert run(folder, configs[name], tmp_path, "--stop-after", str(stop)) == train.INTERRUPTED
    assert (tmp_path / name / "rolling.pt").exists()
    assert run(folder, configs[name], tmp_path) == train.FINISHED
    for kind in ("train", "validation"):
        assert losses(tmp_path, name, kind) == losses(runs, name, kind)
    assert_same_state(tmp_path / name / "final_full.pt", runs / name / "final_full.pt")


def test_original_full_state_needs_the_caps_file(reference, tmp_path):
    """Full states of the released run hold no caps, so midtrain2_s1 refuses to start from one without --kda-caps."""
    folder, configs, runs = reference
    state = checkpoint.read(runs / "midtrain1" / "final_full.pt")
    original = {k: state[k] for k in ("model", "opt", "ema", "step")}
    checkpoint.write(original, str(tmp_path / "original.pt"))
    with pytest.raises(ValueError, match="caps"):
        run(folder, configs["midtrain2_s1"], tmp_path / "a", "--init", str(tmp_path / "original.pt"))
    (tmp_path / "caps.json").write_text(json.dumps({"caps": state["caps"]}))
    assert run(folder, configs["midtrain2_s1"], tmp_path / "b", "--init", str(tmp_path / "original.pt"), "--kda-caps",
               str(tmp_path / "caps.json")) == train.FINISHED
    assert_same_state(tmp_path / "b" / "midtrain2_s1" / "final_full.pt", runs / "midtrain2_s1" / "final_full.pt")


def test_other_caps_than_those_of_the_state_are_refused(reference, tmp_path):
    folder, configs, runs = reference
    own = checkpoint.read(runs / "midtrain1" / "final_full.pt")["caps"]
    start = ("--init", str(runs / "midtrain1" / "final_full.pt"), "--kda-caps", str(tmp_path / "caps.json"))
    (tmp_path / "caps.json").write_text(json.dumps({"caps": {name: cap + 0.5 for name, cap in own.items()}}))
    with pytest.raises(SystemExit, match="own KDA caps"):
        run(folder, configs["midtrain2_s1"], tmp_path / "runs", *start)
    (tmp_path / "caps.json").write_text(json.dumps({"caps": own}))
    assert run(folder, configs["midtrain2_s1"], tmp_path / "runs", *start, "--stop-after", "1") == train.INTERRUPTED


TORCHRUN_STUB = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
for a in "$@"; do
  case $a in configs/*.toml) out=$RUN_DIR/$(basename "$a" .toml); mkdir -p "$out"; touch "$out/final_full.pt" ;; esac
done
"""


@pytest.mark.parametrize("caps", ["", "configs/kda_caps.json"])
def test_run_all_passes_the_caps_file(tmp_path, caps):
    """KDA_CAPS reaches train.py in every stage that run_all.sh starts, and nothing is passed without it."""
    stub = tmp_path / "torchrun"
    stub.write_text(TORCHRUN_STUB)
    stub.chmod(0o755)
    (tmp_path / "midtrain1").mkdir()
    (tmp_path / "midtrain1" / "final_full.pt").touch()    # stands for a published state_full.pt, so run_all.sh skips this stage
    env = dict(os.environ, PATH=f"{tmp_path}:{os.path.dirname(sys.executable)}:{os.environ['PATH']}", DATA_DIR=str(tmp_path),
               RUN_DIR=str(tmp_path), NGPU="1", NNODES="1", CALLS=str(tmp_path / "calls"), KDA_CAPS=caps)
    subprocess.run([str(ROOT / "scripts" / "run_all.sh"), "--to", "sft", "--from", "midtrain1"], env=env, check=True, timeout=120)
    assert [line.split("train.py ")[1] for line in (tmp_path / "calls").read_text().splitlines()] == [
        f"configs/{name}.toml" + (f" --kda-caps {caps}" if caps else "") for name in ("midtrain2_s1", "midtrain2_s2", "sft")]


def test_another_config_cannot_resume(reference, tmp_path):
    folder, configs, _ = reference
    assert run(folder, configs["pretrain"], tmp_path, "--stop-after", "2") == train.INTERRUPTED
    cfg = short_stage("pretrain")
    cfg["optimizer"]["adamw_lr"] = 1e-3
    (tmp_path / "changed.toml").write_text(to_toml(cfg))
    with pytest.raises(SystemExit, match="different config"):
        run(folder, tmp_path / "changed.toml", tmp_path)


def test_gate_stops_the_run(reference, tmp_path):
    folder, _, _ = reference
    cfg = short_stage("pretrain")
    cfg["gate"].update(margin=-100.0, first_step=0)    # every row after the first is a hit
    cfg["validation"]["every_steps"] = 1
    (tmp_path / "strict.toml").write_text(to_toml(cfg))
    assert run(folder, tmp_path / "strict.toml", tmp_path) == train.GATED
    assert "consecutive rows" in (tmp_path / "pretrain" / "STOPPED").read_text()
    assert run(folder, tmp_path / "strict.toml", tmp_path) == train.GATED    # it stays stopped until the file is removed
    assert max(losses(tmp_path, "pretrain")) == 2


@pytest.mark.parametrize("name", ["midtrain2_s1", "sft"])
@pytest.mark.parametrize("first,second", [(2, 1), (1, 2)])
def test_resume_with_another_number_of_processes(reference, tmp_path, name, first, second):
    """Start with `first` processes, stop, finish with `second`. The losses must follow the one-process run up to rounding."""
    folder, configs, runs = reference
    previous = short_stage(name)["init_from"]
    shutil.copytree(runs / previous, tmp_path / previous)
    code, outputs = run_processes(folder, configs[name], tmp_path, first, "--stop-after", "3")
    assert code == 0 and (tmp_path / name / "rolling.pt").exists(), outputs[0]
    code, outputs = run_processes(folder, configs[name], tmp_path, second)
    assert code == 0 and (tmp_path / name / "final_full.pt").exists(), outputs[0]
    assert "resuming" in outputs[0] and "WARNING" not in outputs[0]
    for kind, key in (("train", "loss"), ("train", "grad_norm"), ("validation", "raw"), ("validation", "ema")):
        mine, reference_rows = losses(tmp_path, name, kind), losses(runs, name, kind)
        assert mine.keys() == reference_rows.keys()
        for step in mine:
            assert mine[step][key] == pytest.approx(reference_rows[step][key], rel=2e-3), (kind, key, step)
