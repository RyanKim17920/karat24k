"""Two gloo processes against one, with identical gradients, so that every difference comes from the optimizer code.

MuonH runs each Newton-Schulz update on one process only. These tests check that the result and the saved state do not depend on that split,
which is what allows a full state to be resumed with another number of processes.
"""

import copy

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_optim import fill_gradients, tiny
from tiny_train import stage

from karat import checkpoint
from karat.optim import KaratOptimizer, average_table_gradients

STEPS = 3


def steps(model, opt, first, last):
    for step in range(first, last):
        fill_gradients(model, step)
        opt.set_lr(7e-4 / (step + 1))
        opt.step()


def snapshot(model, opt):
    return copy.deepcopy({"model": model.state_dict(), "opt": opt.state_dict()})


def new():
    model = tiny()
    return model, KaratOptimizer(model, stage("midtrain2_s1")["optimizer"])


def join(rank, folder):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{folder}/rendezvous", rank=rank, world_size=2)


def optimizer_worker(rank, folder):
    join(rank, folder)
    model, opt = new()
    steps(model, opt, 0, STEPS)
    torch.save(snapshot(model, opt), f"{folder}/two_{rank}.pt")
    model, opt = new()
    state = torch.load(f"{folder}/one.pt")    # saved by a single process
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    steps(model, opt, STEPS, 2 * STEPS)
    torch.save(snapshot(model, opt), f"{folder}/one_then_two_{rank}.pt")
    dist.destroy_process_group()


def same(a, b):
    models = all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    for x, y in zip(a["opt"]["optimizers"], b["opt"]["optimizers"], strict=True):
        assert x["state"].keys() == y["state"].keys()
        models &= all(torch.equal(x["state"][i][k], y["state"][i][k]) for i in x["state"] for k in x["state"][i])
    return models


def test_optimizer_does_not_depend_on_the_number_of_processes(tmp_path):
    torch.set_num_threads(1)
    model, opt = new()
    steps(model, opt, 0, STEPS)
    halfway = snapshot(model, opt)
    torch.save(halfway, tmp_path / "one.pt")
    steps(model, opt, STEPS, 2 * STEPS)
    end = snapshot(model, opt)
    mp.spawn(optimizer_worker, (str(tmp_path),), nprocs=2)
    for rank in range(2):
        assert same(torch.load(tmp_path / f"two_{rank}.pt"), halfway)           # 2 processes = 1 process, on every rank
        assert same(torch.load(tmp_path / f"one_then_two_{rank}.pt"), end)      # 1 -> 2
    model, opt = new()
    state = torch.load(tmp_path / "two_1.pt")    # any rank's state is complete
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    steps(model, opt, STEPS, 2 * STEPS)
    assert same(snapshot(model, opt), end)      # 2 -> 1


def table_worker(rank, folder):
    join(rank, folder)
    gen = torch.Generator().manual_seed(rank)
    tables = [torch.nn.Parameter(torch.zeros(50, 4)) for _ in range(2)]
    tables[0].grad = torch.randn(50, 4, generator=gen) * (torch.rand(50, 1, generator=gen) < 0.2)
    if rank == 0:
        tables[1].grad = torch.ones(50, 4)    # the other process has no gradient at all
    expected = [torch.zeros(50, 4) if p.grad is None else p.grad.clone() for p in tables]
    for e in expected:
        dist.all_reduce(e)
    average_table_gradients(tables, 2)
    assert all(torch.equal(p.grad, e / 2) for p, e in zip(tables, expected))
    dist.destroy_process_group()


def test_table_gradients_are_averaged(tmp_path):
    mp.spawn(table_worker, (str(tmp_path),), nprocs=2)


def load_worker(rank, folder, where):
    join(rank, folder)
    state = checkpoint.load_rolling(f"{folder}/{where[rank]}", rank, 2)
    assert state["step"] == 7
    dist.destroy_process_group()


def test_rolling_state_reaches_nodes_without_the_file(tmp_path):
    torch.save({"step": 7}, tmp_path / "rolling.pt")
    mp.spawn(load_worker, (str(tmp_path), ("rolling.pt", "missing.pt")), nprocs=2)
