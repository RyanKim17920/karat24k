# Data pipeline

This folder builds the token files and prompt pools of every training stage. It holds code, recorded decisions (ids and hashes) and licenses. It
holds no training text. Stage 06 stores 48 generated evaluation puzzles that it cannot regenerate.

All stages take the same variable, `DATA_DIR`. Their outputs land where the training, RL and evaluation configs read them.

| step of `build_all.sh` | folder | writes to `$DATA_DIR/` | read by |
|---|---|---|---|
| `pretrain` | [01_pretrain](stages/01_pretrain/README.md) | `pretrain/{train,val}.bin` | `configs/pretrain.toml`, and `val.bin` by every config up to SFT |
| `decon` | [08_decon](stages/08_decon/README.md) | `decon/`, tables of benchmark items | stage 07, and stage 02 with `DECON_RERUN=1` |
| `midtrain1` | [02_midtrain1](stages/02_midtrain1/README.md) | `midtrain1/train.bin`, `midtrain1/midtrain1_used_ids.json` | `configs/midtrain1.toml`, stage 04 |
| `midtrain2` | [03_midtrain2](stages/03_midtrain2/README.md) | `midtrain2_s1/`, `midtrain2_s2/` | `configs/midtrain2_s1.toml`, `configs/midtrain2_s2.toml` |
| `rl_first` | [07_rl_pools](stages/07_rl_pools/README.md) | `rl/rl_ukeys.pre_backfill.npy` and the first pools in `_work/` | the step `rl`. Stage 04 reads the pinned copy `data/common/rl_ukeys.pre_backfill.npy` |
| `agentic_sim` | [05_agentic_sim](stages/05_agentic_sim/README.md) | `agentic_sim/rl/`, `agentic_sim/sft/` | `configs/mopd.json`, stage 04, evaluation |
| `sft` | [04_sft](stages/04_sft/README.md) | `sft/{train,train_mask}.bin` | `configs/sft.toml` |
| `rl` | [07_rl_pools](stages/07_rl_pools/README.md) | `rl/{math,code,if,agentic}/` | `configs/rl_*.json`, `configs/mopd.json` |
| `environments` | [06_environments](stages/06_environments/README.md) | `environments/` | evaluation |

The steps are listed in the order in which they must run. The folder numbers are not that order. [00_tokenizer](stages/00_tokenizer/README.md)
is not a step, because the tokenizer is in the repository (`tokenizer/tokenizer.json`).

Downloads go to `$DATA_DIR/_src/<stage>` and intermediate files to `$DATA_DIR/_work/<stage>`. Stage 04 uses `$DATA_DIR/sft_work`. All three can be
deleted after the build.

## Run

```
DATA_DIR=/path/to/data DRY_RUN=1 bash data/build_all.sh                     # print the commands
DATA_DIR=/path/to/data bash data/build_all.sh pretrain decon midtrain1      # name the steps to run
DATA_DIR=/path/to/data POOLS=/path/to/pools PREP_SFT=/path/to/base_build/sft bash data/build_all.sh
```

Two inputs are not built by these steps. `build_all.sh` stops at the start if one is needed and missing:

- `POOLS`, the 35 source pools of midtrain 2. Only three of them can be rebuilt with this repository.
- `PREP_SFT`, prompt keys of the SFT set of the base build. Stage 0 writes them.

Each stage can also run alone, as its README shows. Stages 02, 04, 07 and 08 have a small `SAMPLE=1` run that needs no other stage. Every stage
ends by comparing its files with the recorded sha256 values and fails on a difference.

The scripts need Linux tools such as `sha256sum` and two Python versions:

| stages | Python | packages | variable |
|---|---|---|---|
| 00 to 04 and 08, Stage 0 | 3.10, the version of the released builds | `requirements/data.txt` | `PY`, default `python` |
| 05, 06 and 07 | 3.12 | named in the README or at the top of the `build.sh` of each stage | `PY312`, default `python3.12` |

All other code in this repository uses Python 3.12.

## The pretraining files

They are published as `ryankim17920/golden-data`, folder `pretrain`. The `pretrain` step is
`stages/01_pretrain/download.sh`. It fetches both files at a pinned revision (76.65 GB and 34 MB), moves them to `$DATA_DIR/pretrain/` and checks
size and sha256. `FILES=val.bin` fetches only the validation file. To place files that you already have, put `train.bin` and `val.bin` in
`$DATA_DIR/pretrain/` and run the same script, which then only checks them.

The step `pretrain_full` rebuilds the files with `run_all.sh` and links the result to `$DATA_DIR/pretrain/`. It needs Stage 0 first.

Every config up to SFT validates on `pretrain/val.bin`. The released model used the same file, with the same size and sha256.

## Stage 0

Stage 0 is the data that the published pretraining files were built on: the base build and the extended build (folder `extended_build`), which is the
base build plus an extension of more documents and fiction. Both are in GPT-2 ids. It also writes the prompt keys of the SFT set and the tables of
benchmark items. You need it only for three things: `pretrain_full`, retraining the tokenizer, and
`PREP_SFT` of stage 04.

```
export GOLDEN_DATA=/path/to/data/_work/golden_data    # the default of the stages, with DATA_DIR=/path/to/data
bash data/build_stage0.sh base                        # only the base build with base_build/sft, the PREP_SFT folder
bash data/build_stage0.sh                             # all of Stage 0, needs the file below
DATA_DIR=/path/to/data bash data/build_all.sh pretrain_full
```

`build_stage0.sh` itself writes to `./data_cache` when `GOLDEN_DATA` is not set. It needs one CPU machine with 32 cores and 200 GB of RAM, and several TB of
disk. The benchmark tables go to `data/contam/out/`.

**One input is not published.** All of Stage 0 and `pretrain_full` need `$GOLDEN_DATA/fineweb-edu-100bt/val.bin` (26,199,862 bytes), a FineWeb-Edu
validation file in GPT-2 ids. Its documents are kept out of the training data. No script here builds it, so both commands stop at the
start without it. `sources.lock.json` of stage 01 has its sha256. The token files of the base build are not published either. The step `base` builds new ones.

Stage 0 is a recipe and not an exact replay. Its downloads were not pinned, and some token budgets given on the command line were not recorded.

## What cannot be rebuilt byte for byte

| output | state |
|---|---|
| tokenizer | exact from its corpus, the extended build of Stage 0, which is not published. The tokenizer itself is in this repository. |
| pretraining files | published with hashes. Parts of the recipe were rebuilt exactly. A full rebuild from public downloads was never run, and it depends on Stage 0, which needs a validation file that is not published. |
| midtrain 1 | the released data was rebuilt exactly from public downloads. The scripts in this repository were run for two of the five sources. |
| midtrain 2 | exact from the source pools. 32 of the 35 pools have no build script here. |
| SFT | the released files were rebuilt exactly, but not with the scripts in this repository, whose full chain was not run. The decontamination masks are stored and were never derived again, and `PREP_SFT` has no recorded hash. |
| agentic_sim | exact. 1,845 random choices are stored in a file. |
| environments | exact. 48 of the 600 Reasoning Gym items are stored, because their random seed is unknown. |
| RL pools | exact from public downloads. On 2026-12-16 all eight pools and the key file had the recorded sha256. The removal of overlapping prompts and the sampling of the backfill are stored results, because their inputs or lists are lost. The stored checks of the code prompts were not repeated. |
| benchmark tables | the released tables were rebuilt exactly. The scripts in this repository were not run for this. |

Every build depends on the pinned dataset revisions staying online. The stage READMEs have the details.

## What is not included

- Training text, token files and source pools. The pretraining files are the only token files that a script here downloads ready-made.
- The benchmark tables. They contain benchmark questions and answers, so stage 08 builds them locally. Do not publish them or train on them.
- The scripts that scanned the SFT, midtrain-2 and RL data for overlap with benchmarks. Their results are stored as ids or masks.
- The build scripts of 32 midtrain-2 pools.

## Other folders

| path | content |
|---|---|
| `build_stage0.sh`, `base/` | Stage 0 |
| `run_all.sh`, `pipeline/` | the pretraining build, also used by stages 02 and 07 |
| `contam/` | benchmark tables of Stage 0 |
| `common/` | the rule that holds RL prompts out of the other data, and the keys of all RL prompts |
| `check_outputs.py` | compares files with an `expected.json` |

[LICENSES.md](LICENSES.md) lists every source with its license. Two sources of midtrain 2 carry non-commercial terms.
