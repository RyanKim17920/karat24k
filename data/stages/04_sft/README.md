# Stage 04: SFT data

Output: `$DATA_DIR/sft/{train,train_mask}.bin`, read by `configs/sft.toml`, plus `train_docs.npy`, the validation files and
`MANIFEST.json`. Tokens are uint16 in windows of 32,768, and the mask marks the tokens that carry loss.

The final mix has 54,116 windows and 1,772,438,034 tokens (padding not counted). It uses the tool-use simulator of
stage 05.

| block | share of tokens |
|---|---|
| simulated tool use | 24.41% |
| chat, with the identity set | 19.66% |
| instruction following | 16.12% |
| agentic | 11.40% |
| code | 9.97% |
| short math | 8.54% |
| long reasoning | 7.23% |
| pretraining replay | 2.66% |

## Run

```
DATA_DIR=/path/to/data SAMPLE=1 bash build.sh        # three small sources and the identity set, about 120 MB of downloads
DATA_DIR=/path/to/data PREP_SFT=/path/to/base_build/sft bash build.sh
```

Python 3.10 or newer with numpy 2.2.6, tokenizers 0.22.2, pyarrow, huggingface_hub and requests. The
two pinned versions are those of the released build. Intermediate files go to `$DATA_DIR/sft_work`. `STEPS="..."` runs a subset of the steps.

A full build needs these files from other stages. The two key files are in the repository, so stage 07 does not have to run first. Each file
except `PREP_SFT` is checked against the sha256 in `expected.json`, and the script stops with a message if it is missing or different. The other
defaults are the places in `$DATA_DIR` where those stages write. The default of `PREP_SFT` is `$DATA_DIR/_work/golden_data/base_build/sft`, from Stage 0 in [data/README.md](../../README.md).

| variable | content | written by |
|---|---|---|
| `USED_IDS` | `midtrain1_used_ids.json`, records already used in midtrain-1 | stage 02 |
| `PREP_SFT` | `<source>/keys.npy`, prompt keys of the SFT set of the base build | `data/base/prep_sft.py` |
| `RL_UKEYS_PRE` | `rl_ukeys.pre_backfill.npy`, 223,372 keys of the first RL pools | stage 07, pinned in `data/common/` |
| `RL_KEYS` | `rl_ukeys.npy`, 437,551 keys of all RL prompts | stage 07, pinned in `data/common/` |
| `AGENTIC_SIM_SFT` | `train.bin`, `train_mask.bin`, `train_docs.npy` of the simulator | stage 05 |

## Steps

`recipe.json` holds the token budgets, shares, limits and seeds of these steps.

1. **fetch**. Downloads the public datasets of `sources.lock.json` at pinned commits. Six large files are used only in part, as byte ranges.
2. **parse**. Turns rows into records and applies, in order: the RL hold-out, the records used in midtrain-1, the split between SFT and the second
   midtrain, format checks, an identity scrub, and a length limit of 32,768 tokens. The scrub drops answers in which the assistant claims to be
   another model or names another maker. Rows are never truncated. The step stops if a download is missing, and it counts and prints the rows that
   it cannot read.
3. **published**. Decodes the published SFT set (`golden-data` `sft/train.bin`, sources `pub_*`) back into records and applies the same filters.
4. **ident**. Writes 2,400 identity conversations from handwritten templates (65 questions, 21 answers, fixed seed). No language model wrote them.
5. **decon**. Unpacks the stored decontamination masks (see below).
6. **budget**. Removes every prompt in the larger RL key set, drops duplicate prompts across sources, fills a token budget per source and packs the
   documents: 188,989 windows, 6,192,681,918 tokens.
7. **rebalance**. Cuts long reasoning from 43.56% to 20% of the tokens, scales chat, instruction following, code and short math up, and adds 3% of
   pretraining documents: 48,001 windows. `manifest.py` must run before this step. The token budgets come from shares rounded to two decimals,
   so the rounding is part of the recipe.
8. **clean**. Removes 13,124 of 921,359 documents (232,096,509 tokens), all because of a reasoning block longer than 8,000 tokens. Packs the rest
   again (40,912 windows), adds the 13,204 simulator windows and shuffles all windows. The `<|user|>` token after a supervised turn becomes a
   training target (139,273 tokens), so that the model learns to stop there.
9. **verify**. Compares everything with `expected.json`. The records of the six `pub_*` sources have no recorded hash, because source names in them
   differ from the released build. The check names them and compares only their size. The packed files are checked by hash and hold none of these names.

`pub_oci`, `qcn_code` and `minimax_code` are parsed and selected but then removed from the mix. They stay in the recipe because they take part in
the random draws and the prompt deduplication.

## Decontamination

The scripts that produced the decontamination decisions are not in this repository, because they cannot run end to end from it. They read the RL
pools, the second midtrain pools and benchmark files that the other stages do not rebuild in that form. `decon_keep_masks.npz` holds their
result: two bit masks per source, one bit per parsed record in file order, and the record counts. It contains no text.
**The masks were never re-derived.** The evidence for them is that their lengths equal the recorded number of records of every source.
The file also holds masks of eight sources that are not in the mix.

The first mask removes a record for any of these reasons:

- It shares long n-grams with a benchmark item, by the rules of `data/pipeline/decon_rules.py`. The benchmarks are SciQ, ARC, OpenBookQA, PIQA,
  HellaSwag, WinoGrande, BoolQ, LAMBADA, MMLU, HumanEval, MBPP, MultiPL-E, GSM8K, MATH, MATH-500, GSM-Symbolic and ArithMark-3.
- It shares a non-template 13-gram or 8-gram with a BFCL (v3, v4) or tau2 item, or a user turn equals a short query of these benchmarks. The
  database records of the telecom domain of tau2-bench were not in the tables ([stage 08](../08_decon/README.md)).
- It carries tools that match a benchmark's tool signatures, or the tau2 domains.
- A user turn equals an IFEval, IFBench or Multi-IF prompt, contains an IFBench constraint template, or covers at least half of the tokens of one
  such prompt with shared 8-grams.

The last rule is weak on purpose. Removing a record for any shared 8-gram with an instruction-following prompt would flag 20 to 50% of long
chat and reasoning records, mostly for generic phrases. Shorter overlaps
with IFEval, IFBench and Multi-IF prompts can therefore remain in the data.

The second mask repeats the rules for LiveCodeBench, BigCodeBench, HumanEval+, MBPP+ and When2Call. For the newer sources it also removes
records whose first user turn shares at least half of its 13-grams with an RL prompt or with the second midtrain pools.

| source | records | removed by mask 1 | removed only by mask 2 | kept |
|---|---|---|---|---|
| math_v4_cot | 180,324 | 988 | 12 | 179,324 |
| sci_vendor | 32,254 | 53 | 7 | 32,194 |
| openthink | 17,185 | 1 | 0 | 17,184 |
| libremath | 23,948 | 36 | 0 | 23,912 |
| agentic_v4 | 199,997 | 76,805 | 64 | 123,128 |
| math_v4_tir | 35,834 | 529 | 0 | 35,305 |
| ukisai | 13,660 | 59 | 0 | 13,601 |
| finance | 7,878 | 0 | 0 | 7,878 |
| if_chat_v4 | 160,137 | 3,005 | 15 | 157,117 |
| chat_v4 | 196,148 | 2,693 | 32 | 193,423 |
| sci_so | 366,944 | 13,519 | 4 | 353,421 |
| compprog | 17,595 | 36 | 2 | 17,557 |
| pub_omr_sft | 128,076 | 164 | 1 | 127,911 |
| pub_st2_think | 77,104 | 59 | 17 | 77,028 |
| pub_st2_instruct | 1,155,097 | 1,760 | 89 | 1,153,248 |
| pub_oci | 810,259 | 3,336 | 16 | 806,907 |
| pub_omi2 | 1,169,119 | 1,618 | 128 | 1,167,373 |
| pub_numina_sft | 410,058 | 127 | 18 | 409,913 |
| bluenimbus | 148,651 | 119 | 0 | 148,532 |
| qcn_code | 43,025 | 132 | 23,124 | 19,769 |
| glm52_think | 26,575 | 156 | 3,808 | 22,611 |
| glm52_code | 168,732 | 344 | 80,608 | 87,780 |
| minimax_code | 14,199 | 26 | 31 | 14,142 |
| so_human | 412,890 | 1,010 | 3,702 | 408,178 |
| cc_human | 27,359 | 15 | 16,266 | 11,078 |

## What was checked, and what was not

- In December 2026 the final mix was rebuilt byte for byte. That run did not use the exact scripts in this folder. It read stored simulator files and the stored masks.
- `SAMPLE=1` was run with the scripts here from fresh downloads, and the records of openthink, libremath, finance and the
  identity set match the recorded sha256. On small synthetic input, selection, packing, both mixes and the decoding of the published set give the same
  bytes as the scripts of the release. **The full chain has not been run with the scripts here.**
- **Unreadable rows.** The scripts of the release skipped rows that they could not read without a count. A check of openthink, libremath, finance and
  ukisai at the pinned commits found none. The other JSON Lines sources were not checked for this.
- **Two key files.** The sources were parsed at two dates with different sets of RL prompt keys, and `build.sh` repeats that. A different set
  changes the record counts, and the masks then no longer fit. `build.py index` stops in that case.
- **Keys of the published set.** The keys in `PREP_SFT` assign each document of the published set to its source. No hash was recorded for them, and a
  rebuild with `data/base/prep_sft.py` has not been compared with the files of the release.
- **Order of the published set.** The released build wrote its blocks in completion order. `published_sft_block_order.json` holds the recovered order.
- **Pretraining replay.** `fetch_replay.py` reads a part of the published file at a pinned commit and checks only its length. A hash is recorded for the
  whole file (`sources.lock.json`), not for this part.
- **Simulator files.** The bins must match the recorded sha256. Stage 05 describes how far they can be regenerated.
- The build depends on the pinned dataset commits staying online.

Licenses of all sources are listed in [data/LICENSES.md](../../LICENSES.md). The models that generated them are named in the source table of
`scripts/parse.py`.
