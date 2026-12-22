# 08_decon: benchmark tables for decontamination

This stage builds the tables of benchmark items that the other stages compare training documents with. Stage 02 reads them when it is run
with `DECON_RERUN=1`, and stage 07 reads them for its full build.

This folder holds only code, item counts and hashes. The tables that it builds contain benchmark questions and answers. Do not publish them
or train on them.

```
DATA_DIR=<dir> [DECON_SRC=<download dir>] [SAMPLE=1] bash build.sh
```

It writes to `$DATA_DIR/decon`, where stages 02 and 07 look for it, and downloads to `$DATA_DIR/_src/08_decon`.

It needs one CPU machine with internet access, about 30 GB of RAM and about 10 minutes on 8 cores. `SAMPLE=1` skips the 4.5 GB LiveCodeBench
download and stops after `bench_math.pkl` and `agentic/`. The script ends by checking sizes and hashes with `../../check_outputs.py`.

Use datasets 4.8.5, huggingface_hub 0.36.2, numpy 2.2.6, tiktoken 0.12.0, pyarrow 25.0.1 and Python 3.10. The pickle files have the same
bytes only with the same numpy version and pickle protocol.

## Steps

| step | script | output | benchmarks added (items) |
|---|---|---|---|
| fetch | `fetch_sources.py` | `$DECON_SRC` | raw files and git sources of `sources.lock.json` |
| bench0 | `build_bench.py` | `bench.pkl` | SciQ 1,000, ARC-Easy 2,376, ARC-Challenge 1,172, OpenBookQA 500, PIQA 1,838, HellaSwag 10,042, Winogrande 1,267, BoolQ 3,270, LAMBADA 5,153, MMLU 14,042 |
| code | `bench_code.py` | `bench_code.pkl` | HumanEval 164, MBPP 974, MultiPL-E 8,222 |
| math | `bench_math.py` | `bench_math.pkl` | GSM8K 2,638 (two per problem), MATH 5,000, MATH-500 500 |
| agentic | `bench_agentic.py` | `agentic/` | BFCL v3 and v4, tau2-bench, IFEval, IFBench, with tool signatures and constraint templates |
| full | `build_full_tables.py` | `bench_full.pkl`, `bench_agentic_full.pkl` and two JSON files | GSM-Symbolic 12,500, ArithMark-3 1,000, Multi-IF 1,218 (English) |
| extra | `build_extra_tables.py` | `bench_code_extra.pkl`, `bench_agentic_extra.pkl` and two JSON files | LiveCodeBench 1,055, BigCodeBench 2,280 (two per task), HumanEval+ 164, MBPP+ 378, When2Call 2,283 |
| midtrain2 | `bench_midtrain2.py` | `midtrain2_bench/` | GSM-Symbolic, ArithMark-3, SIQA 1,954, CommonsenseQA 2,361, Multi-IF 13,447 (all languages), and tables of HellaSwag titles and SIQA contexts |

Text is tokenized with GPT-2 and indexed by 13-grams. Items of 8 to 12 tokens use 8-grams, and shorter items are not indexed. An n-gram that
occurs in more than 1% of the items of one benchmark is dropped as a template.

**Known gap.** For the telecom domain of tau2-bench the tables hold the tasks, policies and tool signatures but not the database records, because
`bench_agentic.py` reads only `db.json` and telecom has a `db.toml`. No training data was checked against those records. We publish no tau2-bench
score for Karat-24K.

There are two different files named `bench_agentic_full.pkl`. The one in `midtrain2_bench/` has every Multi-IF language, the other only English.

## Sources

`sources.lock.json` holds every repository with its revision. `scripts/pins.py` reads it.

- The released builds loaded the datasets without naming a revision. The pins are the revisions found in the caches and logs, or `main` at build
  time. The rebuild below gave the same bytes, which confirms them.
- `social_i_qa` uses the Hub's Parquet conversion (`refs/convert/parquet`), because datasets 4 cannot run the loading script on `main`.
- GSM-Symbolic is CC-BY-NC-ND and Multi-IF is CC-BY-NC. Both were used only to find overlaps and not as training data. See
  [../../LICENSES.md](../../LICENSES.md).

## Verification

On 2026-12-12 all 24 files in `expected.json` were rebuilt from fresh downloads, byte for byte. The scripts here differ from the ones of that run in
comments, paths and one unused download, and have not been run themselves.

The scans that compare training data with these tables are part of the other stages. Their hit lists are not included here.
