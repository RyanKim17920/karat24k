"""Generation stage: runs a model on the benchmark tasks and writes one JSONL file per task. Needs a GPU.

    python -m eval.generate --model MODEL --out DIR [--tasks core] [--modes on,off] [--limit N | task=N,...] [--rows 256]

MODEL is a Karat-24K release folder (model_config.json, weights, tokenizer/tokenizer.json) or a Hugging Face id. Tasks are listed in TASKS. The
groups are `core`, `episodes` (Karat only, multi-turn environments) and `all`. Karat runs GSM8K, MATH-500 and Reasoning Gym with
reasoning off and on, and the other tasks with reasoning off. Baselines have one mode, `chat`.
Output: DIR/<task>__<mode>.jsonl and DIR/gen_meta.json. Existing files are kept unless --force is given. Next step: eval.score.
"""
import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

from eval import needle
from eval.backends import HFBackend, KaratBackend
from eval.data import data_dir, read_jsonl


def budget(off, on):
    return dict(off=off, on=on, chat=off)


TASKS = {  # new tokens per mode, and the modes Karat runs by default
    "gsm8k": (budget(1024, 3072), ("off", "on")),
    "math500": (budget(2048, 4096), ("off", "on")),
    "ifeval": (budget(1536, 3072), ("off",)),
    "humanevalp": (budget(1024, 3072), ("off",)),
    "mbppp": (budget(1024, 3072), ("off",)),
    "bfcl_simple": (budget(384, 2048), ("off",)),
    "bfcl_multiple": (budget(384, 2048), ("off",)),
    "bfcl_parallel": (budget(512, 2048), ("off",)),
    "mmlu": (budget(256, 2048), ("off",)),
    "niah8k": (budget(48, 1024), ("off",)),
    "niah32k": (budget(48, 1024), ("off",)),
    "bfcl4": (budget(512, 512), ("off",)),
    "agentic_sim": (budget(256, 1024), ("off",)),
    "rg_heldout": (budget(256, 1024), ("off", "on")),
    "wp_heldout": (budget(256, 1024), ("off",)),
}
EPISODES = ["agentic_sim", "rg_heldout", "wp_heldout"]
CORE = [t for t in TASKS if t not in EPISODES and t != "bfcl4"]
GROUPS = dict(core=CORE, episodes=EPISODES, all=list(TASKS))


def split_think(text):
    """-> (think or None, answer, closed or None). An unterminated think block gives an empty answer."""
    if "</think>" in text:
        think, answer = text.rsplit("</think>", 1)
        return think.replace("<think>", "").strip(), answer.strip(), True
    if text.lstrip().startswith("<think>"):
        return text.replace("<think>", "").strip(), "", False
    return None, text.strip(), None


def parse_limits(s):
    if s.isdigit():
        return {"*": int(s)}
    return {k: int(v) for k, v in (part.split("=") for part in s.split(",") if part)}


def load_items(task, limit, seed=0):
    items = read_jsonl(data_dir() / f"{task}.jsonl")
    if limit and limit < len(items):  # seeded subsample in the original order (MMLU is sorted by subject)
        items = [items[i] for i in sorted(random.Random(seed).sample(range(len(items)), limit))]
    return items


def run_task(backend, task, mode, path, limit, max_new):
    items = load_items(task, limit)
    if task.startswith("niah"):
        need = items[0]["meta"]["ctx"]
        if backend.ctx_len and backend.ctx_len < need:
            return dict(na=f"model context {backend.ctx_len} < {need}")
        items = needle.build(items, lambda m: backend.count(m, mode), max_new)
    results = backend.generate(items, mode, max_new)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for it, r in zip(items, results):
            think, answer, closed = split_think(r["output"])
            row = dict(id=it["id"], task=task, mode=mode, **r, answer=answer, think_closed=closed, think_chars=len(think or ""),
                       gold=it["gold"], meta=it.get("meta") or {})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return dict(n=len(items), max_new=max_new, gen_tokens=sum(r["gen_tokens"] for r in results),
                finish=dict(Counter(r["finish"] for r in results)), max_prompt_tokens=max(r["prompt_tokens"] for r in results))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tasks", default="core", help="comma list of tasks and groups")
    ap.add_argument("--modes", default="", help="override the Karat modes, for example on,off")
    ap.add_argument("--limit", default="", help="N for every task, or task=N,task=N")
    ap.add_argument("--rows", type=int, default=256, help="decode batch size (baselines use at most 128)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    tasks = [t for name in a.tasks.split(",") if name for t in GROUPS.get(name, [name])]
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        ap.error(f"unknown tasks {unknown}, known: {list(TASKS)} and {list(GROUPS)}")
    limits = parse_limits(a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    is_karat = (Path(a.model) / "model_config.json").exists()
    backend = KaratBackend(a.model, a.rows) if is_karat else HFBackend(a.model, min(a.rows, 128))
    meta_path = a.out / "gen_meta.json"
    previous = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta = dict(model=a.model, kind=backend.kind, arch=backend.arch, ctx_len=backend.ctx_len, tasks=previous.get("tasks", {}))
    for task in tasks:
        max_new, default_modes = TASKS[task]
        modes = ["chat"] if backend.kind == "hf" else [m for m in a.modes.split(",") if m] or default_modes
        for mode in modes:
            path, limit, start = a.out / f"{task}__{mode}.jsonl", limits.get(task, limits.get("*", 0)), time.time()
            if path.exists() and not a.force:
                print(f"skip {path} (exists)", flush=True)
                continue
            if task == "bfcl4":
                from eval import bfcl_v4
                info = bfcl_v4.run(backend, a.out, mode, limit, max_new[mode])
            elif task in EPISODES:
                from eval import episodes
                info = episodes.run(backend, task, mode, path, limit, max_new[mode]) if is_karat else dict(na="Karat only")
            else:
                info = run_task(backend, task, mode, path, limit, max_new[mode])
            meta["tasks"][f"{task}__{mode}"] = dict(info, seconds=round(time.time() - start, 1))
            meta_path.write_text(json.dumps(meta, indent=1))
            print(f"{task}__{mode}: {json.dumps(meta['tasks'][f'{task}__{mode}'])}", flush=True)


if __name__ == "__main__":
    main()
