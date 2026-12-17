# 07_rl_pools: RL prompts

Output: `$DATA_DIR/rl/<domain>/{train,panel}.jsonl` for `math`, `code`, `if` and `agentic`, plus `rl_ukeys.pre_backfill.npy`, the
keys of the first pools. One line is one prompt with its verification data (answer, tests, constraints or expected tool calls). `panel` is the part that was
set aside for evaluation.

| domain | train | panel |
|---|---|---|
| math | 73,298 | 390 |
| code | 45,725 | 310 |
| if | 67,615 | 489 |
| agentic | 63,543 | 481 |

This folder contains code, ids and hashes, and no prompt text. Licenses of the sources are in [../../LICENSES.md](../../LICENSES.md).
`sources.lock.json` pins every file by revision and hash.

```
DATA_DIR=<dir> bash build.sh                 # needs the output of stage 08 in $DATA_DIR/decon, or DECON_OUT=<dir>
DATA_DIR=<dir> SAMPLE=1 bash build.sh        # ten small sources, 0.2 GB of downloads
```

The downloads are 87 GB: 20 GB for the first pools and 67 GB for the backfill. `STEPS=first` stops after the first pools.
With the downloads in place, the build took 20 minutes on 16 cores with `NPROC=12` and used up to 28 GB of memory. It needs about 110 GB of disk space.

Stage 04 reads the keys of the first pools. They are pinned in `../../common/rl_ukeys.pre_backfill.npy`, so stage 04 does not need this build.
`build.sh` compares the keys that it writes with that file. The keys are hashes and contain no prompt text.

## Steps

The pools were built in three rounds: the first pools on 2026-12-05, a removal pass on 2026-12-08, and a backfill later that day.

1. `fetch_sources.py` downloads the pinned files and checks them.
2. `build_sources.py` reads 17 sources. Some are used whole and were kept out of all other training data. From sources that SFT or midtrain also
   use, it takes the rows whose key is 0 modulo 50 (Nemotron-SFT-Math-v4), 20 (Nemotron-SFT-Agentic-v4, OpenCodeInstruct) or 5
   (OpenThink, LibreMath). The key is a hash of the first user turn (`../../common/rl_holdout.py`). ToolACE and When2Call follow neither
   rule.
3. `finalize.py prep` renders the prompts with the chat template and drops prompts over 3,072 tokens and agentic episodes over 4,096.
4. `decon.py` drops prompts that overlap with evaluation sets. Its docstring lists the rules.
5. `finalize.py final` removes duplicates, applies the caps per source, splits off a panel of 500 per domain and writes
   `rl_ukeys.pre_backfill.npy`.
6. `backfill_sources.py` and `backfill.py` add 14 sources: 52,929 math, 31,160 code and 20,098 agentic prompts. `filter` drops answers that
   cannot be checked, duplicates and near duplicates, and problems from the test splits of APPS and CodeContests.
7. `assemble.py` takes the 19,265 prompts in `removed_ids.json` out of the first pools and appends the backfill to the train files.
   IF and the four panels have no backfill.

## Steps that are not shipped as code

**Removal pass on the first pools.** It compared the prompts with our SFT and midtrain-2 data and with more evaluation sets. A prompt was
removed when one of these was true:

- One SFT or midtrain-2 document contained at least 40% of the token 13-grams of its user turns, and at least 3 of them. Not counted were
  13-grams with fewer than 5 distinct tokens, those in more than 2,000 documents of a corpus, and those in more than 0.1% of the RL prompts
  of one domain (at least 5 prompts).
- It matched the tables `bench_full`, `bench_agentic_full`, `bench_code_extra` or `bench_agentic_extra` of stage 08 by the rules `13gram`, `8gram` or `exact` of
  `decon.py`.

That removed 19,646 prompts. Two corrections followed:

- LiveCodeBench: most of its matches were common contest wording ("the input is given from standard input in the following format"). A prompt
  that was flagged only by LiveCodeBench came back when it matched no other evaluation set and when, for each LiveCodeBench problem, it
  shared fewer than 3 specific 13-grams and less than 5% of the problem's 13-grams. A 13-gram is specific when it occurs in only one
  LiveCodeBench problem and in fewer than 5 RL code prompts. This restored 384 prompts.
- When2Call: 3 more prompts were removed because one document of the midtrain-1 replay in midtrain 2 held at least half of their 13-grams.

The scan cannot be repeated. The midtrain-2 files that it read were not kept, and the SFT files that it read are not the SFT data of the release.
`removed_ids.json` is the result of this pass with both corrections.

**Decontamination and sampling of the backfill.** The same rules were applied to the backfill candidates, with the same SFT files
and midtrain-2 files of the same day. The list of the removed ids is not available. `backfill.py select` therefore does not repeat the removal, the check of the recorded tool calls or the sampling under the caps. It
keeps a candidate when its key is in `../../common/rl_ukeys.npy`, the pinned keys of all RL prompts. `recipe.json` has the caps of the
released selection. They were chosen by hand after looking at the size of each source. `select` only checks that no source exceeds them.

**Validation of the code prompts.** The reference solutions of the backfill were run in the sandbox of the RL rewards (`rl/rewards`) with 4
seconds per test. A prompt was dropped when all of its references failed or when its tests were trivial. The results are pinned in
`code_verdicts.json.gz`, because the time limit makes them vary: in a repeated run, 11 of 8,120 X-Coder prompts changed their status.
No build step here runs a downloaded solution.

14,443 of the 31,160 code prompts in the backfill had no reference solution and were not validated: 12,000 from X-Coder, all 1,900 from
Nemotron competitive coding and 543 from SYNTHETIC-1. They have `meta.validated = false`.

## Verification

Done on 2026-12-16 on a Linux x86_64 machine with 16 cores and 128 GB of memory, with the scripts in this folder and fresh downloads:

- All nine files in `expected.json` had the sha256 of the released build. These are the eight released pools and `rl_ukeys.pre_backfill.npy`
  (`74eb80aa...`).
- One metadata key of the GSM8K items is `rl_split` here and had another name in that run. Prompts, answers and line order are the same. The hashes of
  `math/panel.jsonl`, `stage/gsm8k.jsonl` and `stage/gsm8k.prep.jsonl` were computed again from the released files. No copy of `math/train.jsonl`
  and `first/math/*.jsonl` was at hand, so these three have no recorded hash. `build.sh` compares the size of `math/train.jsonl` and prints
  that its content was not checked by hash. The prompt keys of all pools are still compared with `rl_ukeys.npy`.
- The first pools, every intermediate file of the backfill and the three backfill pools have the hashes of the released build
  (`first/` and `backfill/` in `expected_work.json`). So the selection by key gives the same pools as the released selection.
- `SAMPLE=1` passes. The hashes under `stage/` in `expected_work.json` come from this run, because the released build recorded only row counts
  for those files. 32 of the 34 were also built on macOS (arm64) and are identical. The other two were not finished there.
- Counted in the finished code pool: 14,443 of the 31,160 backfilled prompts have `meta.validated = false` and no reference solution.

Rendering works in blocks of 2,000 prompts. The blocks need 2 GB. Tokenizing a whole source at once gives the same bytes but needs 24 GB for
Structured-Outputs-v2 alone. When a worker process is killed, the build stops with an error.

Not shown by this build:

- The removal pass on the first pools, and the decontamination and sampling of the backfill. Their results are pinned in
  `removed_ids.json` and `../../common/rl_ukeys.npy`.
- The validation of the code prompts. Its results are pinned in `code_verdicts.json.gz`, and the reference solutions were not run again.

`build.sh` compares the final files with `expected.json` and fails on any difference. `math/train.jsonl` is compared by size only.
