"""Multi-turn environment tasks (Karat only): agentic_sim, rg_heldout (Reasoning Gym) and wp_heldout (workplace_assistant).

All live episodes advance together. Each round generates one assistant turn per episode from the environment's own context text, the same
text that RL rollouts see, and passes it to env.step. The environment computes success and reward. eval.score aggregates them.

Item files: $DATA_DIR/agentic_sim/rl/heldout.jsonl (600 items), $DATA_DIR/environments/rg_heldout_600.jsonl (600) and
$DATA_DIR/environments/wp_heldout.jsonl (545), all built by the data pipeline.

    python -m eval.episodes --check     replays the scripted solutions of the agentic_sim items. Success must be 100%.
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from agentic_sim.env import MAX_TOKENS
from eval import chat_format
from eval.data import read_jsonl, release_data

FILES = dict(agentic_sim="agentic_sim/rl/heldout.jsonl", rg_heldout="environments/rg_heldout_600.jsonl", wp_heldout="environments/wp_heldout.jsonl")
MAX_ROUNDS = 64  # safety net. The environments end an episode much earlier.


def make_env(item, mode):
    kwargs = dict(T=chat_format, reasoning=mode, max_tokens=MAX_TOKENS)
    if item["spec"].get("ext"):
        from eval.open_envs import OpenEnv
        return OpenEnv(item, **kwargs)
    from agentic_sim.env import SimEnv
    return SimEnv(item, **kwargs)


def load_items(task, limit=0):
    items = read_jsonl(release_data() / FILES[task])
    if limit and limit < len(items):  # the same number of items from every difficulty tier, in file order
        tiers = {}
        for it in items:
            tiers.setdefault(it["meta"]["tier"], []).append(it)
        per_tier = -(-limit // len(tiers))
        items = [it for t in sorted(tiers) for it in tiers[t][:per_tier]][:limit]
    return items


def play(items, generate_turns, task, mode="off"):
    """generate_turns([(item index, context)]) -> [dict(text, finish, gen_tokens, prompt_tokens)]. Returns one result row per item."""
    envs = [make_env(it, mode) for it in items]
    transcripts, turns = [e.ctx for e in envs], [[] for _ in items]
    for env, it in zip(envs, items):
        if it.get("prompt_text") and mode == (it.get("meta") or {}).get("reasoning", "off"):
            assert env.ctx == it["prompt_text"], f"{it['id']}: the rendered prompt differs from the stored one"
    live, rounds, start = list(range(len(items))), 0, time.time()
    while live and rounds < MAX_ROUNDS:
        still_live = []
        for i, turn in zip(live, generate_turns([(i, envs[i].ctx) for i in live])):
            observation, done, info = envs[i].step(turn["text"])
            turns[i].append(dict(turn, cut=info.get("cut")) if done else turn)
            transcripts[i] += turn["text"] + (observation or "")
            if not done:
                still_live.append(i)
        rounds += 1
        print(f"[{task}:{mode}] round {rounds}: {len(live)} live -> {len(still_live)} ({time.time() - start:.0f}s)", flush=True)
        live = still_live
    rows = []
    for env, it, t, transcript in zip(envs, items, turns, transcripts):
        if not env.done:
            env._end("rounds", {})
        result = env.final_reward()
        parts = result["parts"]
        rows.append(dict(id=it["id"], task=task, mode=mode, tier=parts["tier"], domain=parts["domain"], success=result["success"],
                         reward=result["reward"], parts=parts, gen_tokens=sum(x["gen_tokens"] for x in t), turns=t, transcript=transcript))
    return rows


def write_rows(rows, path):
    tmp = Path(path).with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    os.replace(tmp, path)


def run(backend, task, mode, path, limit, max_new):
    def generate_turns(batch):
        results = backend.generate_text([context for _, context in batch], max_new)
        return [dict(text=r["output"], finish=r["finish"], gen_tokens=r["gen_tokens"], prompt_tokens=r["prompt_tokens"]) for r in results]

    rows = play(load_items(task, limit), generate_turns, task, mode)
    write_rows(rows, path)
    return dict(n=len(rows), max_new=max_new, gen_tokens=sum(r["gen_tokens"] for r in rows),
                finish=dict(Counter(t["finish"] for r in rows for t in r["turns"])), success=sum(r["success"] for r in rows) / len(rows))


def scripted_turns(item):
    """The planner's own assistant turns, derived again from the seed in the item id."""
    from agentic_sim import env
    from agentic_sim.episode import make_episode
    env._template = lambda: chat_format
    episode = make_episode(int(item["id"].replace("asim", "")), tier=item["meta"]["tier"])
    assert episode and json.dumps(episode["spec"], sort_keys=True) == json.dumps(item["spec"], sort_keys=True), f"spec mismatch: {item['id']}"
    return list(env.scripted_texts(episode["record"]))


def check(items):
    queues = [scripted_turns(it) for it in items]

    def generate_turns(batch):
        return [dict(text=queues[i].pop(0) if queues[i] else "", finish="script", gen_tokens=0, prompt_tokens=0) for i, _ in batch]

    return play(items, generate_turns, "agentic_sim")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    a = ap.parse_args()
    chat_format.set_tokenizer(a.tokenizer)
    results = check(load_items("agentic_sim", a.limit))
    print(f"success {sum(r['success'] for r in results)}/{len(results)}")
