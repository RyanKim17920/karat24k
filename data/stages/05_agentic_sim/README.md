# Stage 05: agentic_sim, procedural tool-use episodes

`agentic_sim/` at the top of this repository holds small stateful simulators (a calendar, a ledger, a key-value store, a shell, a unit
converter and others) and a scripted planner that uses their tools. No language model writes any text here and no external dataset is read. Every
name, word and value comes from lists in the code. This stage turns the simulators into two outputs.

| output in `$DATA_DIR/agentic_sim/` | content | used by |
|---|---|---|
| `rl/train.jsonl` | 51,211 multi-turn tasks with a target state | on-policy distillation (`configs/mopd.json`, domain `agentic_mt`) |
| `rl/panel.jsonl` | 500 tasks | validation during that run |
| `rl/heldout.jsonl` | 600 tasks, 200 per difficulty tier | the held-out agentic_sim evaluation |
| `sft/` | 232,643 training episodes (432,599,289 tokens, 29,063,864 of them with loss) and 825 validation episodes | stage 04 |

```
DATA_DIR=/path/to/data PY=python3.12 NPROC=8 bash build.sh
```

The script needs numpy 2.2.6 and tokenizers 0.22.2, no GPU and no download. It took about 4
minutes with 8 processes and writes 4.6 GB. At the end it compares 76 files with `expected.json`, which holds the hashes of
the released files. `sft/pack.json` is not compared, because it has no recorded hash.

## What an episode looks like

- **RL tasks** have 1 to 3 user turns and 2 to 8 tool calls. The reward compares the final state with the target state and looks for
  the key values in the answers. The rules are in the docstring of the environment module in `agentic_sim/`.
- **SFT episodes** come in six kinds, listed with their shares in `agentic_sim/episode_sft.py`. Some contain a wrong call, the error it
  returns and the corrected call. The wrong call gets no loss. Some need no tool, or ask the user for a missing value.

## Relation to BFCL and tau-bench

- The design of the SFT episodes followed a failure analysis of another of our models on BFCL. Long tool lists, plain-text errors and requests that no
  listed tool fits are there because that model failed on them. BFCL scores of the released model should be read with this in mind.
- One of the four error styles, `Error during execution: ...`, copies the text format of the BFCL harness. The RL environment also
  returns one tool result per call in the layout of that harness.
- No API definition, text or data of BFCL or tau-bench is used.
- **Tool names.** The simulators list 540 different tool names (24 domains, 4,000 name variants of each). The masked wrong calls use another 64 names.
  None of these 604 names is among the 153 function names in the multi-turn function docs of bfcl_eval 2026.3.23. This covers
  tool names only. The shell simulator has one tool that takes a command string, and it understands commands such as `ls`, `cat`, `mv` and
  `grep`. BFCL's file system class has functions with those names. Topics such as messages, issue tickets and files also occur in both.
- An n-gram overlap report against BFCL and tau-bench was made for the released build. It never removed an episode, and its code is not part of this
  repository. One request was reworded by hand after it shared an 8-gram with BFCL.

## Reproducibility

- Every episode is a function of its seed. The number of processes does not change the output.
- **`second_util.json`.** When an episode asks two questions at once, the released build picked the topic of the second one from a Python
  set. The order of that set depends on the hash seed of the process, which was random and was not recorded. The file pins the
  1,845 picks that differ from the choice the seed gives now. Without it those episodes change, and so do the packed files.
- **The exclusion set of the RL tasks.** `gen_rl.py` drops tasks whose user turns occur in 250,000 other episodes. Those were another
  SFT set that the released model did not train on. The filter is kept because it decides which tasks the pool has. It does not compare the RL tasks
  with the SFT episodes of this stage.

Licenses of all data sources are listed in [data/LICENSES.md](../../LICENSES.md).
