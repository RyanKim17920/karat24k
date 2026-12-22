"""Runs a trainer on the tiny model in one or more processes connected by gloo.

In each process (variables RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT): python workers.py rl|mopd OUT_DIR INTERRUPT_AT OVERRIDES, where OVERRIDES
is a JSON dict of config values. INTERRUPT_AT > 0 sends SIGUSR1 to the last process during that step. Every process saves the training rows,
the gradients and the weights of its last step.
"""
import json
import os
import signal
import socket
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

import tiny
from rl.mopd import MOPDTrainer
from rl.train import Trainer

TRAINERS = dict(rl=Trainer, mopd=MOPDTrainer)


def run(kind, out_dir, interrupt_at=0, **overrides):
    """Run in this process. Returns the trainer."""
    t = tiny.trainer(TRAINERS[kind], out_dir, **overrides)
    train_step, backward = t.train_step, t.backward

    def interrupted_step():
        if t.step + 1 == interrupt_at and t.D.rank == t.D.world - 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return train_step()

    def recorded_backward(rows, ntok):
        t.last_rows, t.last_ntok = rows, ntok
        return backward(rows, ntok)

    t.train_step, t.backward = interrupted_step, recorded_backward
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGUSR1)}
    try:
        t.run()
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
    return t


def run_processes(world, kind, out_dir, interrupt_at=0, **overrides):
    """Returns the printed output of each process."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    root = Path(__file__).resolve().parents[2]
    common = dict(os.environ, WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), OMP_NUM_THREADS="1",
                  PYTHONPATH=os.pathsep.join([str(root), str(root / "tests" / "rl")]))
    command = [sys.executable, __file__, kind, str(out_dir), str(interrupt_at), json.dumps(overrides)]
    procs = [subprocess.Popen(command, env=dict(common, RANK=str(r), LOCAL_RANK=str(r)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) for r in range(world)]
    try:
        logs = [p.communicate(timeout=240)[0] for p in procs]
    finally:
        for p in procs:
            p.kill()
    assert all(p.returncode == 0 for p in procs), "\n".join(logs)
    return logs


def main(kind, out_dir, interrupt_at, overrides):
    torch.set_num_threads(1)
    t = run(kind, out_dir, int(interrupt_at), **json.loads(overrides))
    if hasattr(t, "last_rows"):
        torch.save(dict(rows=[asdict(r) for r in t.last_rows], ntok=t.last_ntok, grads=[p.grad for p in t.params],
                        weights=t.model.state_dict()), os.path.join(out_dir, f"rank{t.D.rank}.pt"))
    if t.D.on:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main(*sys.argv[1:])
