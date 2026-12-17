# Stage 06: held-out environment sets

Two evaluation files. No released run trained on these environments.

| output in `$DATA_DIR/environments/` | items | source |
|---|---|---|
| `rg_heldout_600.jsonl` | 600 | Reasoning Gym 0.1.25 (Apache-2.0), generated from fixed seeds over the 51 tasks of `rg_tasks.json` |
| `wp_heldout.jsonl` | 545 | validation split of `nvidia/Nemotron-RL-agent-workplace_assistant` at the commit in `sources.lock.json` (CC-BY-4.0) |

```
DATA_DIR=/path/to/data PY=python3.12 bash build.sh
```

The script needs `uv`, `curl` and internet access. It creates a virtual environment from `requirements.lock.txt`, downloads the
validation split, checks its sha256, builds both files and compares them with `expected.json`.

## How the items are chosen

- **Reasoning Gym.** For each task, held-out questions come from seed 10,000,000 and skip any question that also appears in the
  training range (seed 1000). The set holds the first 11 items of every task in name order, then the 12th item of the first 39 tasks.
- **workplace_assistant.** Every row of the validation split is rendered in the chat format of the model.

`rg_tasks.json` also records the pilot scores that led to the task list. The tasks were picked with the SFT checkpoint: mostly
tasks it solved between 2% and 90% of the time, plus eight it never solved but got partial credit on. The set is therefore not a
neutral sample of Reasoning Gym, and scores on it should not be compared with scores on the full suite.

## What cannot be regenerated

- **48 pinned items.** Four tasks (`isomorphic_strings`, `knight_swap`, `list_functions`, `ransom_note`) iterate over Python sets of
  strings, so their questions depend on the random hash seed of the process. The seed was not recorded.
  `pinned/rg_heldout_600.jsonl.gz` holds the released lines of these 48 items. They are procedurally generated puzzles.
- **The date.** `time_intervals` writes the current date into its metadata. The script fixes it to 2026-12-11, the day of the released build.
- **One dropped item.** The released build removed `rg_calendar_arithmetic_10000000_28` because it shared an n-gram with a benchmark
  item. The id is fixed in `build_heldout.py`. That check is not repeated here.

Scoring `wp_heldout.jsonl` needs the workplace_assistant tools and tables of NVIDIA NeMo-Gym (Apache-2.0). They are not part of this stage.

Licenses of all data sources are listed in [data/LICENSES.md](../../LICENSES.md).
