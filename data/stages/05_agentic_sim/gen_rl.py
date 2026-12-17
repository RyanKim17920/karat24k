"""RL pool of the agentic_mt domain, from the simulators in agentic_sim/. No model and no external data.

    python data/stages/05_agentic_sim/gen_rl.py --out $DATA_DIR/agentic_sim/rl

heldout.jsonl  seeds 30,000,000 + [0, 3600)    200 items per difficulty tier, the held-out agentic_sim evaluation
panel.jsonl    seeds 20,000,000 + [0, 1000)    the first 500 that pass, the validation panel of the RL runs
train.jsonl    seeds 10,000,000 + [0, 80000)   RL training items

An item is dropped when its tuple of user turns occurs in the exclusion set or in a pool above it. The exclusion set holds the user turns
of the episodes with seeds [0, 250000). Those episodes were another SFT set that the released model did not train on. They are
generated here only because the filter decides which items the RL pool has.
"""
import argparse, collections, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1] / "common")]
from agentic_sim import make_episode  # noqa: E402
from agentic_sim.env import make_item  # noqa: E402
from settings import recipe  # noqa: E402

RECIPE = recipe(HERE)["rl"]; N_EXCLUDE = RECIPE["exclude_episodes"]
POOLS = [(name, p["first_seed"], p["seeds"], p["max_items"]) for name, p in RECIPE["pools"].items()]
CHUNK = 250


def exclude_users(lo):
    eps = (make_episode(s) for s in range(lo, min(lo + CHUNK, N_EXCLUDE)))
    return [tuple(e["spec"]["users"]) for e in eps if e]


def pool_items(args):
    """-> [(user turns, tier, JSON line)]. Held-out seeds cycle through the tiers."""
    name, lo, hi = args; out = []
    for s in range(lo, hi):
        e = make_episode(s, tier=1 + s % 3 if name == "heldout" else None)
        if e: out.append((tuple(e["spec"]["users"]), e["spec"]["tier"], json.dumps(make_item(e["spec"]), ensure_ascii=False) + "\n"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--nproc", type=int, default=os.cpu_count())
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    with Pool(a.nproc) as pool:   # the unordered part only fills a set, so the number of workers does not change the files
        used = {u for part in pool.imap_unordered(exclude_users, range(0, N_EXCLUDE, CHUNK)) for u in part}
        print(f"exclusion set: {len(used)} user-turn tuples, {time.time() - t0:.0f}s", flush=True)
        for name, base, n, cap in POOLS:
            tiers = collections.Counter(); dropped = 0
            with open(f"{a.out}/{name}.jsonl", "w", encoding="utf-8") as f:
                for part in pool.imap(pool_items, [(name, s, min(s + CHUNK, base + n)) for s in range(base, base + n, CHUNK)]):
                    for users, tier, line in part:
                        if cap and tiers.total() >= cap: break
                        if users in used: dropped += 1; continue
                        if name == "heldout" and tiers[tier] >= cap // 3: continue
                        used.add(users); tiers[tier] += 1; f.write(line)
            print(f"{name}: {tiers.total()} items, tiers {dict(sorted(tiers.items()))}, {dropped} dropped as duplicates, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main()
