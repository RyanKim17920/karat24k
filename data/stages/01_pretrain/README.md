# 01_pretrain: golden-data pretrain and midtrain

The outputs are public as `ryankim17920/golden-data`. `data/common/golden_data.py` pins the revision. Most users should download them.
`DATA_DIR=<dir> bash download.sh` puts `train.bin` and `val.bin` in `$DATA_DIR/pretrain/`, where the configs read them, and checks their sha256.
This stage documents the recipe and checks it. Bytes and sha256 values are in `expected.json`.

| file | tokens | documents |
|---|---|---|
| `pretrain/train.bin` (76.65 GB) | 38,326,154,275 | 30,210,754 |
| `pretrain/val.bin` | 17,031,689 | 14,002 |
| `midtrain/train.bin` (20.06 GB) | 10,031,912,797 | 28,927,778 |
| `midtrain/val.bin` | 6,472,588 | 12,158 |

Directory names in the code: `extended_build` is the extended build of Stage 0 in GPT-2 ids (the base build plus an extension),
`pool_build` holds the document pools and `final_build` holds the published files.

## Recipe

`data/run_all.sh` runs the steps, and `DATA_DIR=<dir> SAMPLE=0 bash build.sh` runs it with every Hugging Face download pinned.
It works in `$GOLDEN_DATA` (default `$DATA_DIR/_work/golden_data`) and links the result to `$DATA_DIR/pretrain/`.

1. Pools: `pool.py` reads each source in a fixed order, tokenizes with GPT-2, removes exact duplicates and puts each document in one
   of 32 buckets with a seeded generator. `sources.lock.json` lists every file with its revision and sha256. It must run with 32
   workers, because the worker count fixes the document order.
2. Merge: drop validation documents and other forbidden documents, shuffle, remove exact duplicates across sources.
3. Decontamination: `decon_rules.py`, whose docstring names the rules. The rule `task_format` has an exception for long code and math items. The pools were
   decontaminated without it, so `decon_pool_rule.patch` takes it out, and `build.sh` applies the patch up to the `code_mc` step.
4. Selection, the code and multiple-choice additions, the math pass (rule `math_benchmark`), then `iterate_fix.py`, which repeats decontamination
   and refill until a pass removes nothing.
5. Assembly with the 32k tokenizer.

## Verification (2026-12-12)

All of these matched the release build exactly: two source pools rebuilt from fresh downloads (`cosmo2`, `d_progverif`), pool
decontamination for `pretrain`, `pretrain_code_extra` and `midtrain_mc` with the pool rule, both selection plans, and full
re-assembly of both `train.bin` files from the stored plans and pools. A complete rebuild from public downloads was not run.
The checks did not run on the exact scripts in this folder, which differ in paths and names.

`DATA_DIR=<dir> SAMPLE=1 REF=<dir> bash build.sh` repeats these checks. `REF` is a data root that holds the intermediate files of a full build.

## Limits

- The extended build, its forbid set, its SFT prompt keys and the benchmark tables are not published. Stage 0 in `data/README.md`
  rebuilds them, but it needs one validation file that is not published either (`fineweb-edu-100bt/val.bin`), and its downloads were not pinned, so the revisions in `stage0_upstreams` are mostly inferred from dates.
- `file_lists/` holds the file lists of the base build and its extension, which fix the read order. Copy its `base_build/` folder into `$GOLDEN_DATA`
  before a full rebuild if Stage 0 did not create it.
- The benchmark tables hold benchmark text, so they are not shipped. `data/contam/build_bench.py` builds them.
