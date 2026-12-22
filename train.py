"""Train one stage of Karat-24K: pretrain, midtrain1, midtrain2_s1, midtrain2_s2 or sft.

    torchrun --standalone --nproc_per_node=8 train.py configs/pretrain.toml --data-dir DATA --run-dir RUNS

A stage starts from RUNS/<init_from>/final_full.pt (weights, optimizer state, EMA) and writes to RUNS/<stage>/. Running the same command
again resumes from rolling.pt.

SIGTERM, SIGUSR1, a file SAVE_AND_EXIT in the stage folder or --stop-after save the state and end the run early. Exit codes: 0 finished or saved
early (only a finished stage has final_full.pt), 3 stopped by the gate, with the reason in STOPPED.
"""

import argparse
import contextlib
import dataclasses
import json
import os
import signal
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

from karat import checkpoint, data, optim, schedule
from karat.config import DEFAULT_DATA_DIR, KaratConfig
from karat.model import Karat
from karat.validation import Gate, Validator

POLL_STEPS = 10    # steps between checks of the clock and of signals, which all processes must agree on
FINISHED, GATED, INTERRUPTED = 0, 3, 4
_signal = []


def build_model(loop, config_path):
    cfg = KaratConfig.from_json(config_path) if config_path else KaratConfig()
    return Karat(dataclasses.replace(cfg, loop=loop))


class LossModule(nn.Module):
    """Puts the loss inside forward(), which DistributedDataParallel and torch.compile need."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs, targets, doc_ids, rope_scale, ssmax_pos, loop_k, copy_ramp):
        return self.model.loss(inputs, targets, doc_ids=doc_ids, rope_scale=rope_scale, ssmax_pos=ssmax_pos, loop_k=loop_k,
                               copy_ramp=copy_ramp)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--data-dir", default=os.getenv("DATA_DIR", DEFAULT_DATA_DIR))
    ap.add_argument("--run-dir", default=os.getenv("RUN_DIR", "runs"))
    ap.add_argument("--model-config", help="JSON file of KaratConfig fields (default: the released architecture)")
    ap.add_argument("--init", help="full state to start from (default: final_full.pt of the previous stage)")
    ap.add_argument("--kda-caps", help="JSON file with KDA caps, for a starting state that does not contain them")
    ap.add_argument("--stop-after", type=int, default=0, help="save and exit once this many steps are done")
    ap.add_argument("--compile-mode", default="default", help="torch.compile mode, or 'off'")
    return ap.parse_args(argv)


def setup():
    """(rank, world, device)"""
    cuda = torch.cuda.is_available()
    world = int(os.getenv("WORLD_SIZE", "1"))
    if cuda:
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
        torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    return (dist.get_rank() if world > 1 else 0), world, "cuda" if cuda else "cpu"


def wrap(model, tables, device, world, compile_mode):
    """(module to call, DDP module or None)"""
    module = LossModule(model)
    ddp = None
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP
        # the n-gram tables are averaged separately, row by row
        skip = {id(p) for p in tables}
        DDP._set_params_and_buffers_to_ignore_for_model(module, [n for n, p in module.named_parameters() if id(p) in skip])
        module = ddp = DDP(module, device_ids=[torch.cuda.current_device()] if device == "cuda" else None, bucket_cap_mb=100,
                           gradient_as_bucket_view=True, broadcast_buffers=False)
    if device == "cuda" and compile_mode != "off":
        torch._dynamo.config.optimize_ddp = False
        torch._dynamo.config.automatic_dynamic_shapes = False    # one compilation per context length
        # Without these two settings the backward pass of the looped model takes far longer to compile
        import torch._inductor.config as inductor
        inductor.loop_reindexing_after_fusion = False
        inductor.max_fusion_buffer_group_pairwise_attempts = 8
        module = torch.compile(module, mode=compile_mode)
    return module, ddp


def agree(flag, device, world):
    """True on every process if it is true on any."""
    if world == 1:
        return bool(flag)
    t = torch.tensor(int(bool(flag)), device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def sync_drift(params):
    """Largest difference of a parameter sum between processes. Rank 0's weights are sent to all if there is one."""
    sums = torch.stack([p.detach().float().sum() for p in params]).double()
    high, low = sums.clone(), sums.clone()
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    dist.all_reduce(low, op=dist.ReduceOp.MIN)
    drift = (high - low).abs().max().item()
    if drift > 0:
        for p in params:
            dist.broadcast(p.data, 0)
    return drift


def autocast(device):
    return torch.autocast(device, torch.bfloat16) if device == "cuda" else contextlib.nullcontext()


def run_stage(args):
    cfg = schedule.load_stage(args.config)
    rank, world, device = setup()
    out = os.path.join(args.run_dir, cfg["name"])
    rolling, final = os.path.join(out, "rolling.pt"), os.path.join(out, "final_full.pt")
    stopped = os.path.join(out, "STOPPED")

    def say(*words):
        if rank == 0:
            print(*words, flush=True)

    if os.path.exists(final):
        say(f"{cfg['name']} is already finished: {final}")
        return FINISHED
    if os.path.exists(stopped):
        say(f"{stopped} exists. Read it, then delete it to continue from rolling.pt.")
        return GATED
    if rank == 0:
        os.makedirs(out, exist_ok=True)

    segments = [data.Segment(seg, cfg, args.data_dir, rank, world) for seg in cfg["segments"]]
    locate, steps = schedule.SegmentMap(cfg["segments"]), schedule.total_steps(cfg)
    run = {key: cfg[key] for key in ("name", "seed", "tokens_per_step", "loop", "copy_ramp_steps", "segments", "data", "optimizer", "schedule",
                                     "ema", "guards")}
    run["file_tokens"] = [len(seg.tokens) for seg in segments]

    torch.manual_seed(cfg["seed"])
    model = build_model(cfg["loop"], args.model_config).to(device)
    opt = optim.KaratOptimizer(model, cfg["optimizer"])    # before any weights are loaded: the split depends on the init
    params, tables = list(model.parameters()), [p for n, p in model.named_parameters() if n.startswith(optim.TABLE_PREFIX)]
    gate, ema, caps, start = Gate(cfg["gate"]), None, None, 0

    state = checkpoint.load_rolling(rolling, rank, world)
    if state is not None:
        if state["run"] != run:
            raise SystemExit(f"{rolling} was written with a different config or different data files")
        ema, caps, start = checkpoint.restore(model, opt, state, device), state["caps"], state["step"]
        gate.load_state_dict(state["gate"])
        say(f"resuming {cfg['name']} at step {start}")
    elif "init_from" in cfg:
        path = args.init or os.path.join(args.run_dir, cfg["init_from"], "final_full.pt")
        state = checkpoint.read(path)
        ema = checkpoint.start_from(model, opt, state, cfg["ema"]["mode"], device)
        if cfg["guards"]["kda_cap_source"] == "inherit":
            caps = checkpoint.read_caps(state, args.kda_caps)
            if state.get("caps") is not None and caps != state["caps"]:
                raise SystemExit(f"{path} has its own KDA caps and they differ from {args.kda_caps}. Run without --kda-caps (or KDA_CAPS).")
        say(f"starting {cfg['name']} from {path}")
    del state
    guards = optim.Guards(model, cfg["guards"], caps)
    module, ddp = wrap(model, tables, device, world, args.compile_mode)
    validator = Validator(cfg["validation"], args.data_dir, rank, world, device)
    loop_k = 2 if cfg["loop"] else 1
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda number, frame: _signal.append(number))

    def save(name, obj):
        """rank 0 writes, everyone waits. `obj` is a function so that the other processes do not build the state."""
        if rank == 0:
            checkpoint.write(obj(), os.path.join(out, name))
        if world > 1:
            dist.barrier()

    def full(done):
        return lambda: checkpoint.full_state(model, opt, ema, done, run, guards.caps, gate.state_dict())

    def record(**row):
        if rank == 0:
            with open(os.path.join(out, "log.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")

    def evaluate(seg, ramp):
        """Validation uses the RoPE scale and SSMax position of the current segment."""
        def forward(m, x, y, doc_ids):
            with autocast(device):
                return m.loss(x, y, doc_ids=doc_ids, rope_scale=seg.rope_scale, ssmax_pos=seg.ssmax_pos, loop_k=loop_k, copy_ramp=ramp)
        return validator(model, ema, forward)

    model.train()
    peak, ck = cfg["optimizer"]["adamw_lr"], cfg["checkpoint"]
    last_save = last_log = time.time()
    last_step, flag = start, os.path.join(out, "SAVE_AND_EXIT")
    for step in range(start, steps):
        where = locate(step)
        seg = segments[where.segment]
        lr = schedule.learning_rate(step, peak, steps, cfg["schedule"])
        opt.set_lr(lr)
        ramp = torch.tensor(schedule.copy_ramp(step, cfg["copy_ramp_steps"]), device=device)
        inputs, targets, n_targets = seg.batch(where.local_step)
        loss_sum = torch.zeros((), device=device)
        for i in range(0, seg.per_rank, seg.micro):
            last = i + seg.micro >= seg.per_rank
            y, weight = data.micro_weight(targets[i:i + seg.micro], n_targets, world)
            x = inputs[i:i + seg.micro]
            if device == "cuda":
                x, y = (t.pin_memory().to(device, non_blocking=True) for t in (x, y))
            with ddp.no_sync() if ddp is not None and not last else contextlib.nullcontext():
                with autocast(device):
                    loss = module(x, y, data.document_ids(x), seg.rope_scale, seg.ssmax_pos, loop_k, ramp)
                (loss * weight).backward()
            loss_sum += loss.detach().float() * weight
        if world > 1:
            optim.average_table_gradients(tables, world)
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["optimizer"]["clip_grad_norm"]).item()
        if norm != norm or norm == float("inf"):
            raise SystemExit(f"gradient norm is {norm} at step {step}. The update was not applied. Rerun to resume from rolling.pt.")
        guards.before_step()
        opt.step()
        opt.zero_grad()
        guards.after_step()
        if cfg["ema"]["mode"] != "off":
            ema = checkpoint.update_ema(ema, params, cfg["ema"]["beta"])
        done = step + 1
        problem = gate.grad_norm(step, norm)

        if step % ck["log_every_steps"] == 0 or done == steps:
            drift = 0.0
            if world > 1:
                dist.all_reduce(loss_sum)
                drift = sync_drift(params)
            now = time.time()
            rate = (done - last_step) * cfg["tokens_per_step"] / max(1e-9, now - last_log)
            last_log, last_step = now, done
            say(f"step {step} loss {loss_sum.item() / world:.4f} grad_norm {norm:.3f} lr {lr:.4e} context {seg.seq_len} tok/s {rate:,.0f}"
                + (f" WARNING drift {drift:.1e}, weights synchronised" if drift else ""))
            record(kind="train", step=step, loss=loss_sum.item() / world, grad_norm=norm, lr=lr, context=seg.seq_len)

        if step % cfg["validation"]["every_steps"] == 0 or done == steps:
            losses = evaluate(seg, ramp)
            say(f"step {step} validation raw {losses['raw']:.4f}" + ("" if losses["ema"] is None else f" ema {losses['ema']:.4f}"))
            record(kind="validation", step=step, **losses)
            problem = gate.validation(step, losses) or problem

        if done < steps and done % ck["keep_every_steps"] == 0:
            folder = f"keep/step_{done:07d}"
            save(f"{folder}/raw.pt", lambda: checkpoint.weights(model))
            if ema is not None:
                save(f"{folder}/ema.pt", lambda: checkpoint.weights(model, ema))
            if ck["keep_full"]:
                save(f"{folder}/full.pt", full(done))

        if problem and done < steps:
            save("rolling.pt", full(done))
            if rank == 0:
                with open(stopped, "w") as f:
                    f.write(f"after step {step}: {problem}\n")
            say(f"STOPPED after step {step}: {problem}")
            return GATED
        if done < steps and (done % POLL_STEPS == 0 or done == args.stop_after):
            halt = agree(_signal or os.path.exists(flag), device, world) or done == args.stop_after
            if halt or agree(rank == 0 and time.time() - last_save >= ck["rolling_seconds"], device, world):
                save("rolling.pt", full(done))
                last_save = time.time()
            if halt:
                if rank == 0 and os.path.exists(flag):
                    os.remove(flag)
                say(f"saved {rolling} after {done} steps, exiting")
                return INTERRUPTED

    save("final_raw.pt", lambda: checkpoint.weights(model))
    if ema is not None:
        save("final_ema.pt", lambda: checkpoint.weights(model, ema))
    save("final_full.pt", full(steps))
    if rank == 0 and os.path.exists(rolling):
        os.remove(rolling)
    say(f"{cfg['name']} finished after {steps} steps")
    return FINISHED


if __name__ == "__main__":
    code = run_stage(parse_args())
    if dist.is_initialized():
        dist.destroy_process_group()
    sys.exit(GATED if code == GATED else 0)
