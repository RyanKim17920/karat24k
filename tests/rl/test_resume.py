import json

import pytest
import torch

import tiny
import workers
from rl.train import Row
from test_mopd import checkpoints, settings

TIMES = ("t_", "panel_s")


def overrides(kind, folder):
    return settings(checkpoints(folder)) if kind == "mopd" else {}


def logs(folder, name):
    """Records without times."""
    with open(folder / "logs" / f"{name}.jsonl") as f:
        return [{k: v for k, v in json.loads(line).items() if not k.startswith(TIMES)} for line in f]


def state(folder):
    return torch.load(folder / "rolling.pt", weights_only=True)


def assert_same(a, b, where=""):
    assert type(a) is type(b), where
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), where
    elif isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            if not str(k).startswith(TIMES):
                assert_same(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{where}/{i}")
    else:
        assert a == b, where


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("kind", ["rl", "mopd"])
def test_interrupted_run_equals_uninterrupted_run(tmp_path, kind, world):
    """SIGUSR1 in one process during step 3 of 5. Weights, optimizer, prompt statistics of every process and logs must be equal."""
    kw = dict(overrides(kind, tmp_path), steps=5, reweight_every=2)
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    workers.run_processes(world, kind, whole, **kw)
    workers.run_processes(world, kind, parts, interrupt_at=3, **kw)
    assert state(parts)["step"] == 3 and not (parts / "final.pt").exists()
    out = workers.run_processes(world, kind, parts, **kw)
    assert "resumed at step 3" in out[0]
    a, b = state(whole), state(parts)
    assert a["step"] == 5 and len(a["ranks"]) == world
    assert_same(a, b)
    for name in ("train", "panel", "panel_counts", "events"):
        assert logs(whole, name) == logs(parts, name)
    assert not [e for e in logs(whole, "events") if e["rule"] == "param_drift"]


@pytest.mark.parametrize("kind", ["rl", "mopd"])
def test_two_processes_give_the_gradient_of_the_whole_batch(tmp_path, kind):
    kw = dict(overrides(kind, tmp_path), steps=1, groups_per_step=16)
    workers.run_processes(2, kind, tmp_path / "run", **kw)
    r0, r1 = (torch.load(tmp_path / "run" / f"rank{r}.pt") for r in (0, 1))
    assert_same(r0["weights"], r1["weights"])
    assert r0["rows"] and r1["rows"] and r0["rows"] != r1["rows"]
    rows = [Row(**r) for r in r0["rows"] + r1["rows"]]
    assert r0["ntok"] == r1["ntok"] == sum(sum(r.mask) for r in rows)
    t = tiny.trainer(workers.TRAINERS[kind], tmp_path / "one", **kw)
    t.backward(rows, r0["ntok"])
    torch.nn.utils.clip_grad_norm_(t.params, t.cfg.grad_clip)
    for p, g in zip(t.params, r0["grads"]):
        assert torch.allclose(p.grad, g, atol=1e-6, rtol=1e-4)


def test_other_number_of_processes(tmp_path):
    workers.run_processes(2, "rl", tmp_path, steps=2)
    out = workers.run_processes(1, "rl", tmp_path, steps=3)
    assert "warning" in out[0] and state(tmp_path)["step"] == 3 and len(state(tmp_path)["ranks"]) == 1


def test_crash_while_saving_keeps_the_old_state(tmp_path, monkeypatch):
    t = workers.run("rl", tmp_path, steps=2)

    def killed(obj, path):
        with open(path, "wb") as f:
            f.write(b"partial")
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(torch, "save", killed)
        t.save_rolling()
    assert state(tmp_path)["step"] == 2


def test_save_and_exit_file(tmp_path):
    t = tiny.trainer(workers.TRAINERS["rl"], tmp_path, steps=4)
    train_step = t.train_step

    def step():
        (tmp_path / "SAVE_AND_EXIT").touch()
        return train_step()

    t.train_step = step
    t.run()
    assert t.step == 1 and state(tmp_path)["step"] == 1 and not (tmp_path / "SAVE_AND_EXIT").exists()
    assert workers.run("rl", tmp_path, steps=4).step == 4
