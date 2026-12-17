# Stage 03: midtrain-2 data

Midtrain 2 trains on documents that are not cut at window borders. Every row holds whole documents, each ending in EOS (32752), and the rest of
the row is filled with EOS. Tokens are uint16.

| output in `$DATA_DIR/` | row length | tokens |
|---|---|---|
| `midtrain2_s1/train_2k.bin` | 2,048 | 604,162,050 |
| `midtrain2_s1/train_4k.bin` | 4,096 | 3,430,281,218 |
| `midtrain2_s2/train_8k.bin` | 8,192 | 306,536,450 |
| `midtrain2_s2/train_16k.bin` | 16,384 | 535,429,122 |
| `midtrain2_s2/train_32k.bin` | 32,768 | 689,733,634 |

`configs/midtrain2_s1.toml` and `configs/midtrain2_s2.toml` read these files. Each folder also has `val.bin`, the source of every document
(`*_docsrc.npy`, `*_docs.npz`) and the plan (`work/plan.npz`, `work/plan.json`).

## What can be rebuilt

**This stage cannot be rebuilt from public data with this repository alone.** It starts from 35 source pools, and only three of them have a
build script here: `r_libremath`, `r_math_v4` and `p_pretrain_chunks`. `r_libremath` and `r_math_v4` still need their
`removals/rl_ukeys.npy`, which is not published, and `p_pretrain_chunks` needs the pool `p_pretrain`. The scripts that read the other sources and removed duplicates are not included.

With the source pools the stage is exact. On 2026-12-12 all 32 output files came out byte for byte, in 13.7 minutes on 16 CPUs with 120 GB of
memory. That run used separate scripts for these steps. `assemble.py` was compared with them on small synthetic pools only, where
all files were identical. `expected.json` lists 25 of the 32 files. The other seven were GPT-2 copies for an overlap check, and `assemble.py`
does not write them.

## Run

```
DATA_DIR=/path/to/data POOLS=/path/to/pools bash build.sh
DATA_DIR=/path/to/data POOLS=/path/to/pools SAMPLE=1 bash build.sh     # both plans and only the validation files
```

Use Linux, Python 3.10 or newer, numpy 2.2.6, tokenizers 0.22.2 and tiktoken 0.12.0. There is no download, except for the GPT-2 vocabulary that
tiktoken fetches on first use. At the end the script compares the files with `expected.json` and exits with code 2 if one differs.

The three pools that can be rebuilt also need pyarrow and huggingface_hub:

```
python scripts/rebuild_pool.py r_libremath --out /path/to/pools                                # 28 MB download
python scripts/rebuild_pool.py r_math_v4 --out /path/to/pools                                  # 5.5 GB download
python scripts/rebuild_pool.py p_pretrain_chunks --out /path/to/pools --pools /path/to/pools  # cut from the pool p_pretrain
```

The script exits with code 2 if the document or token count differs from the recorded one. These commands were checked on synthetic input. The
real downloads were not run with them.

## Steps

`build.sh` runs these steps for stage 1 and then for stage 2. Stage 2 reads the plan and the validation documents of stage 1.

1. `assemble.py plan` takes a token target per pool from `inputs/composition_s<stage>.json`, chooses documents at random and packs them into rows.
   It leaves out documents removed by the filters of a pool, RL prompts (`data/common/rl_ukeys.npy`), second copies of a source document and
   all validation documents. The seeds are 2404 for stage 1 and 2405 for stage 2.
2. `assemble.py prune` removes the documents that a later overlap check found and packs the rows again. Its seed is the plan seed plus one.
3. `assemble.py write` tokenizes the documents and writes the files.

## Files in `inputs/`

- `removals_s1/`, `removals_s2/` and `holdout_mix_b/removals/` are the recorded results of the decontamination passes: document numbers per
  pool, no text. They are not recomputed here, because the scans are not part of this repository.
- `holdout_mix_a/` and `holdout_mix_b/` describe two other mixes of these pools. No released model was trained on them. Their validation documents stay held
  out in the final mix, so the lists are needed.
- `composition_s1.json` and `composition_s2.json` hold the mix of each stage. `plan.json` stores them and its hash is checked, so an edit changes
  that hash. The sorted pool names set the pool numbers and the random draws, so a renamed pool must keep its place in that order.
  In `plan.json`, `holdout_block` is the block of a pool in this mix and `restored_vs_strict` counts documents that the unused, stricter filter
  in `remove_docs.npy` would also have removed.

## Source pools

A pool is a folder with `pool.bin` (GPT-2 ids), `index.npz` (start, lengths, key and tag per document), `stats.json`, `removals/*.npy` and
the optional `remove_docs.npy`. `removals` in `sources.lock.json` lists the removal files of each pool, and the build stops if one is
missing. The table comes from `sources.lock.json`, which has full revisions, file lists, filters, licenses and
the models that generated the text. Tokens count this repository's tokenizer with EOS, for the whole pool. The mix uses part of each pool.

Only sizes were recorded for the pools, no hashes. The source files have a sha256 only for `r_libremath` and `r_math_v4`.

| pool | block | stages | documents | tokens | built from |
|---|---|---|---|---|---|
| `a_agentic_v4` | agentic | 1, 2 | 202,163 | 1,285,718,963 | `nvidia/Nemotron-SFT-Agentic-v4` @ `18b60c5a` |
| `a_if_chat_v4` | agentic | 1, 2 | 80,802 | 285,213,062 | `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4` @ `53cb67a8` |
| `a_math_v4_tir` | agentic | 1, 2 | 11,743 | 134,652,007 | `nvidia/Nemotron-SFT-Math-v4` @ `84d42ad0` |
| `a_swe_misc` | agentic | 1, 2 | 2,528 | 45,330,346 | `whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces` @ `0212a89e`, `AlienKevin/SWE-smith-rs-minimax-m2.5-trajectories` @ `dfd98db8`, `greghavens/glm-5.2-coding-and-debugging-traces` @ `f115b668` |
| `a_swe_openswe` | agentic | 1, 2 | 32,569 | 531,701,951 | `nvidia/Open-SWE-Traces` @ `4fa4c2ae` |
| `a_terminal_pivot` | agentic | 1, 2 | 2,169 | 36,045,225 | `nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1` @ `eaef2694` |
| `c_atomic` | commonsense | 1, 2 | 1,839 | 3,461,082 | `Estwld/atomic2020-origin` @ `82293ed3` |
| `c_behaviors_general` | commonsense | 1, 2 | 60,296 | 199,960,529 | `IFM/Pretrain-Behaviors` @ `3345e13d` |
| `c_conceptnet` | commonsense | 1, 2 | 3,876 | 6,785,850 | `conceptnet5/conceptnet5` @ `075e1c60` |
| `c_cosmo2` | commonsense | 1, 2 | 744,744 | 428,151,346 | `HuggingFaceTB/smollm-corpus` @ `3ba9d605` |
| `c_cosmo_wikihow` | commonsense | 1, 2 | 179,191 | 162,883,021 | `HuggingFaceTB/cosmopedia` @ `0ae6ec63` |
| `c_glucose` | commonsense | 1, 2 | 4,584 | 17,014,290 | `community-datasets/glucose` @ `5841bc7e` |
| `k_code_stackedu` | code | 1, 2 | 493,114 | 458,288,509 | `common-pile/stackv2_edu_filtered` @ `c354dbe8` |
| `k_code_swallow2` | code | 1, 2 | 510,821 | 1,021,613,081 | `tokyotech-llm/swallow-code-v2` @ `a98c80e3` (first 3.6 GB) |
| `k_code_webdense` | code | 1, 2 | 65,032 | 105,198,194 | stage 01: the pretrain document pools fwedu4, dclm and finepdfs |
| `l_fiction` | longdoc | 2 | 8,059 | 120,037,869 | stage 01 and 02: their Project Gutenberg pools |
| `l_finepdfs_edu` | longdoc | 2 | 25,242 | 350,003,680 | `HuggingFaceFW/finepdfs-edu` @ `9cfabe21` |
| `l_longmino` | longdoc | 2 | 29,836 | 450,587,326 | `allenai/dolma3_longmino_pool` @ `564e991b` |
| `l_retrieval` | longdoc | 2 | 16,597 | 233,648,751 | stage 03: the pools l_longmino, l_finepdfs_edu, l_fiction, c_cosmo2 and p_pretrain, with seed 20261208 |
| `l_transduction` | longdoc | 2 | 4,525 | 54,013,949 | `nvidia/Nemotron-SFT-Long-Context-Transduction-v1` @ `90fa9816` |
| `p_midtrain1` | replay | 1, 2 | 2,629,123 | 750,027,494 | stage 02: train.bin |
| `p_pretrain` | replay | 1, 2 | 829,468 | 1,000,028,259 | stage 01: train.bin |
| `p_pretrain_chunks` | replay | 1, 2 | 90,115 | 273,489,046 | stage 01: train.bin, through the pool p_pretrain |
| `r_behaviors` | reasoning | 1, 2 | 82,917 | 259,822,552 | `IFM/Pretrain-Behaviors` @ `3345e13d` |
| `r_codeio_ifm` | reasoning | 1, 2 | 118,664 | 284,369,179 | `IFM/Code-Reasoning` @ `e971bd78` |
| `r_codeio_pyedu` | reasoning | 1, 2 | 89,960 | 123,176,519 | `hkust-nlp/CodeIO-PyEdu-Reasoning` @ `6f45f6f4` (first 1.5 GB) |
| `r_ifm_math` | reasoning | 1, 2 | 154,625 | 160,906,437 | `IFM/Math-Reasoning` @ `e2492957` |
| `r_libremath` | reasoning | 1, 2 | 24,065 | 3,152,804 | `opencerebral/LibreMath-v1` @ `f13e158f` |
| `r_logic` | reasoning | 1, 2 | 20,557 | 43,019,497 | `tasksource/ruletaker` @ `a3e0880b`, `tasksource/prontoqa` @ `2b99cc18`, `tasksource/folio` @ `04c74061`, `datatune/LogiQA2.0` @ `edbf6440`, `MiniMaxAI/SynLogic` @ `bb4297b8` |
| `r_math_v4` | reasoning | 1, 2 | 105,686 | 725,638,843 | `nvidia/Nemotron-SFT-Math-v4` @ `84d42ad0` |
| `r_openthink` | reasoning | 1, 2 | 16,989 | 2,254,448 | `FloorIsAwake/OpenThink-v1.1` @ `68c11341` |
| `r_procpile` | reasoning | 1, 2 | 254,914 | 603,272,293 | `reasoning-core/procedural-pile` @ `0e321653` |
| `r_science_v2` | reasoning | 1, 2 | 28,792 | 377,298,104 | `nvidia/Nemotron-SFT-Science-v2` @ `6536a502` |
| `s_dolmino_stem` | stem | 1, 2 | 1,444,190 | 741,135,406 | stage 02: the document pool of midtrain 1 |
| `s_midtrain1_stemqa` | stem | 1, 2 | 3,854,223 | 840,004,891 | stage 02: train.bin |

`a_math_v4_tir` leaves out the rows that midtrain 1 used. Stage 02 writes that list.

Two sources, GLUCOSE and LogiQA2.0, carry non-commercial terms. See section 1 of [data/LICENSES.md](../../LICENSES.md).
