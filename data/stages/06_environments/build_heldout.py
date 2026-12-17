"""Build the two held-out environment sets that the release evaluation reads.

usage: PYTHONHASHSEED=0 python build_heldout.py <validation.jsonl> <out_dir>

  wp_heldout.jsonl      every row of the workplace_assistant validation split, rendered as a multi-turn tool-use item
  rg_heldout_600.jsonl  600 Reasoning Gym items over the tasks of rg_tasks.json

No training pool is written. The Reasoning Gym training questions are generated only because the held-out set skips every
question that also appears there.
"""
import datetime
import gzip
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", ".."), os.path.join(HERE, "..", "..", "common")]
from eval.chat_format import render_prompt  # noqa: E402
from settings import recipe  # noqa: E402

RECIPE = recipe(HERE); TRAIN_SEED, HELDOUT_SEED, N_SLICE = RECIPE["train_seed"], RECIPE["heldout_seed"], RECIPE["items"]
BUILD_DAY = tuple(RECIPE["build_day"])
RG_SUFFIX = "\n\nGive only the final answer inside <answer></answer> tags."
DECON_DROP = {"rg_calendar_arithmetic_10000000_28"}   # removed by the benchmark n-gram check of the released build


def freeze_today():
    """Pin the two places where reasoning_gym's time_intervals task reads the current date."""
    import reasoning_gym.arithmetic.time_intervals as ti
    from dateutil import parser

    class Date(datetime.date):
        @classmethod
        def today(cls): return cls(*BUILD_DAY)

    class Parser:
        @staticmethod
        def parse(s, *a, **k):
            k.setdefault("default", datetime.datetime(*BUILD_DAY))
            return parser.parse(s, *a, **k)

    ti.date, ti.parser = Date, Parser


def rg_item(task, entry, idx, seed, tier):
    e = json.loads(json.dumps({k: entry[k] for k in ("question", "answer", "metadata")}, default=str))
    spec = dict(ext="rgym", id=f"rg_{task}_{seed}_{idx}", task=task, entry=e, users=[entry["question"] + RG_SUFFIX], tools=[], tier=tier,
                domain=f"rgym/{task}", n_steps=0, max_attempts=1)
    msgs = [dict(role="user", content=spec["users"][0])]
    return dict(id=spec["id"], domain="agentic_mt", source="reasoning_gym/" + task, messages=msgs, tools=[], spec=spec,
                prompt_text=render_prompt(msgs, [], "off"), meta=dict(reasoning="off", tier=tier, env="rgym", domain=spec["domain"], task=task))


def rg_heldout(job):
    """The held-out items of one task, in generation order."""
    task, conf = job
    import reasoning_gym
    freeze_today()
    train = reasoning_gym.create_dataset(task, size=conf["train"], seed=TRAIN_SEED)
    seen = {e["question"] for e in (train[i] for i in range(conf["train"])) if e["answer"] is not None}
    n = conf["heldout"] * 3
    held = reasoning_gym.create_dataset(task, size=n, seed=HELDOUT_SEED)
    items = []
    for i in range(n):
        e = held[i]
        if e["answer"] is None or e["question"] in seen: continue
        items.append(rg_item(task, e, i, HELDOUT_SEED, conf["tier"]))
        if len(items) == conf["heldout"]: break
    return task, [it for it in items if it["id"] not in DECON_DROP]


def slice_evenly(per_task, total):
    """The first total // n items of every task in name order, then one more from each of the first tasks until total is reached."""
    tasks = sorted(per_task); k = total // len(tasks)
    out = [it for t in tasks for it in per_task[t][:k]]
    return out + [per_task[t][k] for t in tasks[:total - len(out)]]


def restore(lines, pinned):
    """Replace every line whose id is in `pinned` by the pinned line. All pinned ids must be used."""
    out, used = [], set()
    for line in lines:
        i = json.loads(line)["id"]
        if i in pinned: used.add(i)
        out.append(pinned.get(i, line))
    missing = sorted(set(pinned) - used)
    if missing: raise ValueError(f"pinned items not found in the generated set: {missing[:5]}")
    return out


def wp_item(r):
    inp = r["responses_create_params"]["input"]
    system = "\n".join(m["content"] for m in inp if m["role"] == "system")
    user = next(m["content"] for m in inp if m["role"] == "user")
    tools = [dict(name=t["name"], description=t.get("description", ""), parameters=t["parameters"]) for t in r["responses_create_params"]["tools"]]
    gt = r["ground_truth"] if isinstance(r["ground_truth"], list) else json.loads(r["ground_truth"])
    n = len(gt); tier = 1 if n <= 1 else (2 if n == 2 else 3)
    cat = r["category"].replace("workplace_assistant_", "")
    spec = dict(ext="workplace", id=f"wp_{r['id']}", system=system, users=[user], tools=tools, ground_truth=gt, category=cat, tier=tier,
                domain=f"workplace/{cat}", n_steps=n + 1)
    msgs = [dict(role="system", content=system), dict(role="user", content=user)]
    return dict(id=spec["id"], domain="agentic_mt", source="nemo_gym/workplace_assistant", messages=msgs, tools=tools, spec=spec,
                prompt_text=render_prompt(msgs, tools, "off"), meta=dict(reasoning="off", tier=tier, env="workplace", domain=spec["domain"], n_gt=n))


def main(validation, out):
    if os.environ.get("PYTHONHASHSEED") != "0": raise SystemExit("set PYTHONHASHSEED=0, see README.md")
    os.makedirs(out, exist_ok=True)
    with open(validation, encoding="utf-8") as f, open(f"{out}/wp_heldout.jsonl", "w", encoding="utf-8") as g:
        for line in f: g.write(json.dumps(wp_item(json.loads(line)), ensure_ascii=False) + "\n")
    tasks = json.load(open(f"{HERE}/rg_tasks.json"))
    # slice_evenly sorts the tasks, so the number of workers does not change the file
    with Pool(min(32, os.cpu_count())) as p: per_task = dict(p.imap_unordered(rg_heldout, tasks.items()))
    with gzip.open(f"{HERE}/pinned/rg_heldout_600.jsonl.gz", "rt", encoding="utf-8") as f: pinned = {json.loads(l)["id"]: l for l in f}
    lines = restore([json.dumps(it) + "\n" for it in slice_evenly(per_task, N_SLICE)], pinned)
    with open(f"{out}/rg_heldout_600.jsonl", "w", encoding="utf-8") as f: f.writelines(lines)
    print(f"wrote {len(lines)} Reasoning Gym items from {len(per_task)} tasks")


if __name__ == "__main__":
    main(*sys.argv[1:3])
