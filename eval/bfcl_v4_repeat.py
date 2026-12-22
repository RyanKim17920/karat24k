"""Repeat-call diagnostics for the BFCL v4 multi-turn categories. Reads the official result files, needs no GPU and no bfcl-eval.

An entry is a list of user turns, a user turn is a list of steps, and a step is one model reply. Per category:
  repeat_call_rate      calls identical to a call in the step before (same user turn, same name and arguments) / all calls
  turn_repeat_frac      share of user turns with such a repeat
  turn_limit_frac       share of user turns that hit the official limit of 20 steps. The entry ends there.
  entry_forcequit_frac  share of entries that hit the limit
  mean_steps            steps per user turn, including the final reply without a call
  bad_entries           entries without a list of steps, for example after an error
"""
import json
from pathlib import Path

from eval.scoring.bfcl_ast import parse_calls

STEP_LIMIT = 20  # bfcl_eval MAXIMUM_STEP_LIMIT. The reply that breaks the limit is stored as step 21.


def call_keys(text):
    calls, _ = parse_calls(text if isinstance(text, str) else json.dumps(text))
    return [f"{c.get('name')}|{json.dumps(c.get('arguments'), sort_keys=True, ensure_ascii=False, default=str)}" for c in calls if isinstance(c, dict)]


def count(entries):
    c = dict(n_entries=0, n_turns=0, n_calls=0, n_repeat=0, turns_with_repeat=0, turns_at_limit=0, entries_at_limit=0, n_steps=0, bad_entries=0)
    for entry in entries:
        turns = entry.get("result")
        if not isinstance(turns, list) or not all(isinstance(t, list) for t in turns):
            c["bad_entries"] += 1
            continue
        c["n_entries"] += 1
        c["entries_at_limit"] += any(len(t) > STEP_LIMIT for t in turns)
        for turn in turns:
            c["n_turns"] += 1
            c["n_steps"] += len(turn)
            c["turns_at_limit"] += len(turn) > STEP_LIMIT
            previous, repeats = set(), 0
            for step in turn:
                keys = call_keys(step)
                c["n_calls"] += len(keys)
                repeats += sum(k in previous for k in keys)
                previous = set(keys)
            c["n_repeat"] += repeats
            c["turns_with_repeat"] += repeats > 0
    return c


def rates(c):
    def share(a, b):
        return c[a] / c[b] if c[b] else None

    return dict(n_entries=c["n_entries"], n_turns=c["n_turns"], n_calls=c["n_calls"], n_repeat=c["n_repeat"],
                repeat_call_rate=share("n_repeat", "n_calls"), turn_repeat_frac=share("turns_with_repeat", "n_turns"),
                turn_limit_frac=share("turns_at_limit", "n_turns"), mean_steps=share("n_steps", "n_turns"),
                entry_forcequit_frac=share("entries_at_limit", "n_entries"), bad_entries=c["bad_entries"])


def compute(out):
    """-> {category: rates, "all": rates}, also written to OUT/bfcl4/repeat_calls.json. None without multi-turn results."""
    folder, counts = Path(out) / "bfcl4", {}
    for path in sorted(folder.glob("root/result/*/multi_turn/BFCL_v4_multi_turn_*_result.json")):
        with open(path, encoding="utf-8") as f:
            counts[path.name[len("BFCL_v4_"):-len("_result.json")]] = count(json.loads(line) for line in f if line.strip())
    if not counts:
        return None
    total = {k: sum(c[k] for c in counts.values()) for k in next(iter(counts.values()))}
    result = {name: rates(c) for name, c in [*counts.items(), ("all", total)]}
    (folder / "repeat_calls.json").write_text(json.dumps(result, indent=1))
    return result
