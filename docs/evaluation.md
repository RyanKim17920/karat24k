# Evaluation

Every score here comes from our own harness, not from other model cards: full test sets, greedy decoding and zero-shot chat prompts. Reasoning or thinking
is off unless a row says otherwise. Karat-24K is the released model, MOPD step 50. The evaluation ran on 2026-12-21 and 22.

- [Scores](#scores)
- [Before you compare](#before-you-compare)
- [Settings](#settings)
- [Standard errors](#standard-errors)
- [Reasoning on and off](#reasoning-on-and-off)
- [BFCL v4 by category](#bfcl-v4-by-category)
- [Scores after each training stage](#scores-after-each-training-stage)
- [Raw scores](#raw-scores)

## Scores

<picture>
<source media="(prefers-color-scheme: dark)" srcset="../assets/karat24k-benchmarks-table-full-dark.png">
<img alt="Benchmark table: scores in percent of Karat-24K and four small chat models on all benchmarks, by category. The same table is below as text." src="../assets/karat24k-benchmarks-table-full-light.png">
</picture>

<details>
<summary>The table as text</summary>

<table>
<thead><tr>
<th align="left"></th>
<th align="center">Karat-24K<br><sub>247.7M</sub></th>
<th align="center">LFM2.5-350M<br><sub>354.5M</sub></th>
<th align="center">LFM2-350M<br><sub>354.5M</sub></th>
<th align="center">SmolLM2-360M-Instruct<br><sub>361.8M</sub></th>
<th align="center">KLM-1.6-Chat<br><sub>99.0M</sub></th>
</tr></thead>
<tbody>
<tr><td colspan="6"><b>Knowledge</b></td></tr>
<tr>
<td><b>Multidisciplinary knowledge</b><br><sub>MMLU</sub></td>
<td align="center">36.4</td>
<td align="center"><strong>37.9</strong></td>
<td align="center">36.8</td>
<td align="center">25.4</td>
<td align="center">26.5</td>
</tr>
<tr><td colspan="6"><b>Instruction Following</b></td></tr>
<tr>
<td><b>Verifiable instructions</b><br><sub>IFEval, mean of 4 metrics</sub></td>
<td align="center">48.8</td>
<td align="center"><strong>78.4</strong></td>
<td align="center">64.4</td>
<td align="center">40.8</td>
<td align="center">70.2</td>
</tr>
<tr>
<td><b>All instructions in a prompt</b><br><sub>IFEval, prompt strict</sub></td>
<td align="center">41.0</td>
<td align="center"><strong>73.2</strong></td>
<td align="center">56.2</td>
<td align="center">33.6</td>
<td align="center">64.0</td>
</tr>
<tr><td colspan="6"><b>Math</b></td></tr>
<tr>
<td><b>Grade school math</b><br><sub>GSM8K</sub></td>
<td align="center"><strong>52.2</strong></td>
<td align="center">30.1</td>
<td align="center">40.5</td>
<td align="center">6.1</td>
<td align="center">22.1</td>
</tr>
<tr>
<td><b>Competition math</b><br><sub>MATH-500</sub></td>
<td align="center"><strong>28.2</strong></td>
<td align="center">14.0</td>
<td align="center">24.0</td>
<td align="center">0.0</td>
<td align="center">16.0</td>
</tr>
<tr><td colspan="6"><b>Coding</b></td></tr>
<tr>
<td><b>Python functions</b><br><sub>HumanEval+</sub></td>
<td align="center">17.7</td>
<td align="center">13.4</td>
<td align="center">12.2</td>
<td align="center"><strong>18.9</strong></td>
<td align="center">14.0</td>
</tr>
<tr>
<td><b>Basic Python problems</b><br><sub>MBPP+</sub></td>
<td align="center"><strong>31.5</strong></td>
<td align="center">28.0</td>
<td align="center">6.1</td>
<td align="center">23.8</td>
<td align="center">18.0</td>
</tr>
<tr><td colspan="6"><b>Tool Use</b></td></tr>
<tr>
<td><b>One function, one call</b><br><sub>BFCL simple</sub></td>
<td align="center">74.0</td>
<td align="center"><strong>81.0</strong></td>
<td align="center">78.8</td>
<td align="center">12.8</td>
<td align="center">68.5</td>
</tr>
<tr>
<td><b>Choice among functions</b><br><sub>BFCL multiple</sub></td>
<td align="center"><strong>75.0</strong></td>
<td align="center">63.0</td>
<td align="center">45.0</td>
<td align="center">6.5</td>
<td align="center">64.5</td>
</tr>
<tr>
<td><b>Several calls in one turn</b><br><sub>BFCL parallel</sub></td>
<td align="center"><strong>60.0</strong></td>
<td align="center">55.5</td>
<td align="center">41.5</td>
<td align="center">1.5</td>
<td align="center">25.5</td>
</tr>
<tr>
<td><b>Function calling suite</b><br><sub>BFCL v4, partial overall</sub></td>
<td align="center">19.2</td>
<td align="center"><strong>22.4</strong></td>
<td align="center">15.9</td>
<td align="center">9.8</td>
<td align="center">10.9</td>
</tr>
<tr><td colspan="6"><b>Long Context</b></td></tr>
<tr>
<td><b>Retrieval in 8k tokens</b><br><sub>Needle in a haystack, 8k</sub></td>
<td align="center"><strong>100.0</strong></td>
<td align="center"><strong>100.0</strong></td>
<td align="center"><strong>100.0</strong></td>
<td align="center">94.0</td>
<td align="center"><strong>100.0</strong></td>
</tr>
<tr>
<td><b>Retrieval in 32k tokens</b><br><sub>Needle in a haystack, 32k</sub></td>
<td align="center"><strong>100.0</strong></td>
<td align="center"><strong>100.0</strong></td>
<td align="center"><strong>100.0</strong></td>
<td align="center">--</td>
<td align="center">86.0</td>
</tr>
</tbody>
</table>
</details>

<ol>
<li><sub>Scores in percent. The best score in each row is bold, ties included, even when the lead is not significant.</sub></li>
<li><sub>The number under each model name is its parameter count.</sub></li>
<li><sub>Empty cells (--) mean that the test is longer than the context of the model.</sub></li>
</ol>

[![Bar charts of twelve benchmark scores in percent for Karat-24K and four small chat models. MMLU: Karat-24K 36.4, LFM2.5-350M 37.9, LFM2-350M 36.8, SmolLM2-360M-Instruct 25.4, KLM-1.6-Chat 26.5. IFEval, mean of 4 metrics: Karat-24K 48.8, LFM2.5-350M 78.4, LFM2-350M 64.4, SmolLM2-360M-Instruct 40.8, KLM-1.6-Chat 70.2. GSM8K: Karat-24K 52.2, LFM2.5-350M 30.1, LFM2-350M 40.5, SmolLM2-360M-Instruct 6.1, KLM-1.6-Chat 22.1. MATH-500: Karat-24K 28.2, LFM2.5-350M 14.0, LFM2-350M 24.0, SmolLM2-360M-Instruct 0.0, KLM-1.6-Chat 16.0. HumanEval+: Karat-24K 17.7, LFM2.5-350M 13.4, LFM2-350M 12.2, SmolLM2-360M-Instruct 18.9, KLM-1.6-Chat 14.0. MBPP+: Karat-24K 31.5, LFM2.5-350M 28.0, LFM2-350M 6.1, SmolLM2-360M-Instruct 23.8, KLM-1.6-Chat 18.0. BFCL simple: Karat-24K 74.0, LFM2.5-350M 81.0, LFM2-350M 78.8, SmolLM2-360M-Instruct 12.8, KLM-1.6-Chat 68.5. BFCL multiple: Karat-24K 75.0, LFM2.5-350M 63.0, LFM2-350M 45.0, SmolLM2-360M-Instruct 6.5, KLM-1.6-Chat 64.5. BFCL parallel: Karat-24K 60.0, LFM2.5-350M 55.5, LFM2-350M 41.5, SmolLM2-360M-Instruct 1.5, KLM-1.6-Chat 25.5. BFCL v4, partial overall: Karat-24K 19.2, LFM2.5-350M 22.4, LFM2-350M 15.9, SmolLM2-360M-Instruct 9.8, KLM-1.6-Chat 10.9. Needle in a haystack, 8k: Karat-24K 100.0, LFM2.5-350M 100.0, LFM2-350M 100.0, SmolLM2-360M-Instruct 94.0, KLM-1.6-Chat 100.0. Needle in a haystack, 32k: Karat-24K 100.0, LFM2.5-350M 100.0, LFM2-350M 100.0, SmolLM2-360M-Instruct not run, KLM-1.6-Chat 86.0.](../assets/karat24k-benchmarks.png)](../assets/karat24k-benchmarks.png)

*Scores in percent, from the table above. Every panel starts at zero and has its own scale. Parameter counts are in the legend.*

- **Ahead of every baseline:** GSM8K and BFCL multiple, by more than two standard errors of the difference. The leads over LFM2.5-350M on MBPP+ and BFCL
  parallel are about one standard error, which is weak evidence.
- **MATH-500:** Karat-24K has the best score (28.2), and its lead over three baselines is larger than two standard errors. The lead over LFM2-350M (24.0)
  is about 1.5 standard errors. A paired exact test gives p = 0.07, so it is not significant.
- **Behind LFM2.5-350M:** IFEval (48.8 against 78.4), MMLU, BFCL simple and BFCL v4. LFM2-350M is also ahead on the first three, and the much smaller
  KLM-1.6-Chat on IFEval.
- **Behind SmolLM2-360M-Instruct:** HumanEval+, within the standard error.
- **Answer length:** on MATH-500 the mean length is 655 tokens with reasoning off and 1,234 with it on.

## Before you compare

### The release scores

- **Choice of the step:** step 50 was picked by comparing steps 25, 50 and 75 on checks that included subsets of these benchmarks, which gives a small
  upward bias.

### Overlap with the training data

- **Text that remains:** the filter removed copies in benchmark format and kept other text that overlaps, such as prose and code. The table gives the share
  of test items with at least 50% of their tokens covered by matching runs of 13 tokens (8 for very short items) anywhere in the published training files.
  The matches can come from different documents. The table covers only these two files, and we did not measure the effect on the scores.

| Benchmark | Pretraining file | Midtraining 1 file |
|---|---:|---:|
| MMLU | 6.37% | 2.12% |
| GSM8K | 0.04% | 0.08% |
| MATH-500 | 9.00% | 21.40% |
| HumanEval | 30.49% | 37.20% |
| MBPP | 1.85% | 13.04% |

- **GSM8K:** the RL prompts include the GSM8K training split.
- **IFEval:** the SFT filter removed a prompt only when the overlap covered 50% of it, so shorter overlaps with IFEval prompts can remain.
- **BFCL:** the design of our tool-use simulator, a source of SFT and RL data, followed a failure analysis of another of our models on BFCL. One of its error
  styles copies the text format of the BFCL harness. It uses no BFCL functions, text or data.
- **All benchmarks:** the [data section](training.md#data) describes the filter against test data and what it can miss.

### The scorers

- **HumanEval+ and MBPP+:** a solution that calls `exit(0)` passes for every model, because the tests then never run. We do not know how often it happened.
- **BFCL simple, multiple and parallel:** our scorer did not check calls against the tool schema, for any model. It still compares the parameters and
  values with the ground truth, so it rejects parameters that are not listed there and missing ones that are required. With the schema checks on, the verdict
  changes for one of the 800 gold calls. We do not know the effect on the scores.
- **BFCL v4:** not the leaderboard number. Web search, Java and JavaScript were not run, and the official weights are rescaled over what ran. For
  Karat-24K, one item ran out of GPU memory and one was longer than the context cap. Both count as wrong. One conversation that fills the memory for later
  items was also too long and did not run.
- **Repeatability:** generation is not fully repeatable from run to run. Two BFCL v4 categories generated twice with the same code gave other outputs in
  143 of 400 and 108 of 240 entries. Small differences are within this noise.

## Settings

- **Models:** the baselines ran in bf16 with their own chat templates, with thinking off where the template has a switch. Karat-24K ran with its trained
  loop count.
- **Output limits:** answers were cut at 1,024 new tokens for GSM8K and 2,048 for MATH-500, or 3,072 and 4,096 with reasoning on.
- **Answers cut off at the limit:** on MATH-500 13.2% for Karat-24K (15.6% with reasoning on), 30% for KLM-1.6-Chat and 45% for SmolLM2-360M-Instruct. On
  MMLU 10% for LFM2-350M.
- **KLM-1.6-Chat with thinking on**, its default: 26.3 on GSM8K, 16.0 on MATH-500 and 65.4 on IFEval prompt strict. Its MBPP+, MMLU and BFCL scores were
  lower than with thinking off.
- **BFCL v4 context caps:** 16k tokens for KLM-1.6-Chat, 8k for SmolLM2-360M-Instruct, 65,536 for Karat-24K and none for the LFM models. This affects the
  multi-turn and memory rows.
- **Revisions:** the evaluation used the code in this repository, with the dataset and baseline revisions of
  [`sources.lock.json`](../eval/sources.lock.json). All raw outputs were saved, and the scores are computed from them.

## Standard errors

| Standard error, in points | Test items | Karat-24K | LFM2.5-350M | LFM2-350M | SmolLM2-360M-Instruct | KLM-1.6-Chat |
|---|---:|---:|---:|---:|---:|---:|
| MMLU | 14,042 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 |
| IFEval, mean of 4 metrics | 541 | 2.1 | 1.8 | 2.1 | 2.1 | 2.0 |
| IFEval, prompt strict | 541 | 2.1 | 1.9 | 2.1 | 2.0 | 2.1 |
| GSM8K | 1,319 | 1.4 | 1.3 | 1.4 | 0.7 | 1.1 |
| MATH-500 | 500 | 2.0 | 1.6 | 1.9 | 0.0 | 1.6 |
| HumanEval+ | 164 | 3.0 | 2.7 | 2.6 | 3.1 | 2.7 |
| MBPP+ | 378 | 2.4 | 2.3 | 1.2 | 2.2 | 2.0 |
| BFCL simple | 400 | 2.2 | 2.0 | 2.0 | 1.7 | 2.3 |
| BFCL multiple | 200 | 3.1 | 3.4 | 3.5 | 1.7 | 3.4 |
| BFCL parallel | 200 | 3.5 | 3.5 | 3.5 | 0.9 | 3.1 |
| Needle in a haystack, 8k | 50 | 0.0 | 0.0 | 0.0 | 3.4 | 0.0 |
| Needle in a haystack, 32k | 50 | 0.0 | 0.0 | 0.0 | -- | 4.9 |

One binomial standard error, approximate for the IFEval mean. The BFCL v4 scores have none.

## Reasoning on and off

| Benchmark | Test items | Reasoning off | Reasoning on |
|---|---:|---:|---:|
| GSM8K | 1,319 | **52.2 ± 1.4** | 50.3 ± 1.4 |
| MATH-500 | 500 | **28.2 ± 2.0** | **28.2 ± 2.0** |

Reasoning on did not help on these two sets. GSM8K is lower with it by about one standard error, and MATH-500 is the same.

## BFCL v4 by category

| Benchmark | Test items | Karat-24K | LFM2.5-350M | LFM2-350M | SmolLM2-360M-Instruct | KLM-1.6-Chat |
|---|---:|---:|---:|---:|---:|---:|
| BFCL v4, partial overall | 4,756 | 19.2 | **22.4** | 15.9 | 9.8 | 10.9 |
| Non-live |  | 61.9 | **63.9** | 44.1 | 5.9 | 42.9 |
| Live |  | 39.5 | **51.4** | 27.8 | 3.2 | 28.0 |
| Irrelevance |  | 70.8 | **82.6** | 69.2 | 69.0 | 16.1 |
| Multi-turn |  | 1.3 | **3.8** | 0.0 | 0.0 | 0.0 |
| Memory |  | 3.9 | 3.7 | 4.5 | 4.9 | **5.4** |

Karat-24K trails LFM2.5-350M in every category except memory, where all models are near zero. Over several turns it often repeats a call.

## Scores after each training stage

| Benchmark | Test items | After SFT | Joint RL, step 75 | Release (MOPD, step 50) |
|---|---:|---:|---:|---:|
| MMLU | 14,042 | 36.1 ± 0.4 | 35.4 ± 0.4 | **36.4 ± 0.4** |
| IFEval, mean of 4 metrics | 541 | 41.1 ± 2.1 | **48.9 ± 2.1** | 48.8 ± 2.1 |
| IFEval, prompt strict | 541 | 33.3 ± 2.0 | 40.7 ± 2.1 | **41.0 ± 2.1** |
| GSM8K | 1,319 | 48.1 ± 1.4 | 50.3 ± 1.4 | **52.2 ± 1.4** |
| GSM8K, reasoning on | 1,319 | 47.5 ± 1.4 | **50.5 ± 1.4** | 50.3 ± 1.4 |
| MATH-500 | 500 | **28.4 ± 2.0** | 27.8 ± 2.0 | 28.2 ± 2.0 |
| MATH-500, reasoning on | 500 | 23.2 ± 1.9 | 28.0 ± 2.0 | **28.2 ± 2.0** |
| HumanEval+ | 164 | 17.1 ± 2.9 | 17.1 ± 2.9 | **17.7 ± 3.0** |
| MBPP+ | 378 | 23.8 ± 2.2 | **33.3 ± 2.4** | 31.5 ± 2.4 |
| BFCL simple | 400 | 72.5 ± 2.2 | 72.0 ± 2.2 | **74.0 ± 2.2** |
| BFCL multiple | 200 | 72.5 ± 3.2 | 69.5 ± 3.3 | **75.0 ± 3.1** |
| BFCL parallel | 200 | 58.0 ± 3.5 | 58.5 ± 3.5 | **60.0 ± 3.5** |
| BFCL v4, partial overall | 4,756 | 19.5 | **20.2** | 19.2 |
| BFCL v4, irrelevance |  | 67.5 | **82.5** | 70.8 |
| Our tool-use simulator, success rate | 600 | 90.3 ± 1.2 | 89.7 ± 1.2 | **92.0 ± 1.1** |

Distillation, the last step, raised MMLU, BFCL multiple and BFCL simple by at least two paired standard errors. The other core benchmarks changed by less
than that. MATH-500 with reasoning off did not change across the stages, with 28.4, 27.8 and 28.2 all inside the standard error. BFCL v4 fell from 20.2 to
19.2 overall and from 82.5 to 70.8 on irrelevance. The release calls tools when it should not more often than the joint RL model does.

## Raw scores

- [`results.json`](results/results.json): every score on this page, as a fraction, with the settings.
- [`bfcl_v4_categories.json`](results/bfcl_v4_categories.json): BFCL v4 by single category for every model.
- [`stage_checks.json`](results/stage_checks.json): the checks during RL that were used to choose steps and teachers.
