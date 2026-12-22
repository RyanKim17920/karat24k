# Karat-24K

Training, evaluation and inference code for Karat-24K, a 247.7M-parameter English chat model trained from scratch on 53.9B pretraining/midtraining tokens (~7.2e19 FLOPs). It runs 8 of its 24 blocks twice, mixes linear and global attention, and has a switch for step-by-step reasoning.

[Release page](https://ryankim.me/blog/karat-24k/) · [Technical report](https://ryankim.me/blog/karat-24k-report/) · [Model](https://huggingface.co/ryankim17920/karat-24k) · [Stage checkpoints](https://huggingface.co/ryankim17920/karat-24k-checkpoints) · [Pretraining data](https://huggingface.co/datasets/ryankim17920/golden-data) ·
[Architecture](docs/architecture.md) · [Evaluation](docs/evaluation.md) · [Training](docs/training.md) · [Reproduction guide](docs/REPRODUCE.md)

> [!IMPORTANT]
> The released model was trained with separate code per stage. This repo puts the same recipe into one clean code base, which has **not** itself run the full training.

## Benchmark results

<picture>
<source media="(prefers-color-scheme: dark)" srcset="assets/karat24k-benchmarks-table-dark.png">
<img alt="Benchmark table: scores in percent of Karat-24K and four small chat models on MMLU, IFEval, GSM8K, MATH-500, HumanEval+, MBPP+ and BFCL v4. The same table is below as text." src="assets/karat24k-benchmarks-table-light.png">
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
<td><b>Function calling suite</b><br><sub>BFCL v4, partial overall</sub></td>
<td align="center">19.2</td>
<td align="center"><strong>22.4</strong></td>
<td align="center">15.9</td>
<td align="center">9.8</td>
<td align="center">10.9</td>
</tr>
</tbody>
</table>
</details>

<ol>
<li><sub>Percent. Bold marks the best score in a row, even when the lead is not significant.</sub></li>
<li><sub>Our own harness, full test sets, greedy decoding, zero-shot, reasoning or thinking off.</sub></li>
<li><sub>BFCL v4 ran without web search, Java and JavaScript, so this is not the leaderboard number.</sub></li>
</ol>

Karat-24K has the best GSM8K score of the five models (52.2 against 40.5 for LFM2-350M, the next best) and the best BFCL multiple score (75.0 against 64.5 for KLM-1.6-Chat). Both leads are larger than two standard errors. It also has the best MATH-500 score (28.2). That lead is clear over three baselines. Over LFM2-350M (24.0) it is only about 1.5 standard errors (paired exact test, p = 0.07).

It is far behind LFM2.5-350M on IFEval (48.8 against 78.4), and also behind it on MMLU, BFCL simple and BFCL v4. The MBPP+ lead over LFM2.5-350M is about one standard error. SmolLM2-360M-Instruct is ahead on HumanEval+, within the standard error.

Before you compare:

- The evaluation ran on 2026-12-21 and 22 with our public code and pinned revisions. All raw outputs were saved.
- Distillation step 50 was chosen over steps 25 and 75 with checks that included subsets of these benchmarks. This gives a small upward bias.
- The code scorer accepts `exit(0)` for every model.
- The overlap filter kept looser matches. At least half the text of 21% of MATH-500 and 37% of HumanEval items appears in the published midtraining file ([overlap table](docs/evaluation.md#overlap-with-the-training-data)). The RL prompts include the GSM8K training split.

[Full 13-row table, standard errors and caveats](docs/evaluation.md)

## Training efficiency

<picture>
<source media="(prefers-color-scheme: dark)" srcset="assets/karat24k-efficiency-table-dark.png">
<img alt="Training efficiency table: training tokens and estimated training FLOPs of Karat-24K and four small chat models. The same table is below as text." src="assets/karat24k-efficiency-table-light.png">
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
<tr><td colspan="6"><b>Pretraining and Midtraining</b></td></tr>
<tr>
<td><b>Training tokens</b><br><sub>Positions trained</sub></td>
<td align="center">53.9B</td>
<td align="center">28T</td>
<td align="center">11T</td>
<td align="center">4T</td>
<td align="center">208B</td>
</tr>
<tr>
<td><b>Training FLOPs</b><br><sub>Our estimates, causal counting</sub></td>
<td align="center">7.2e19</td>
<td align="center">6.4e22<br><sub>assumed length</sub></td>
<td align="center">2.6e22</td>
<td align="center">1.0e22</td>
<td align="center">1.4e20</td>
</tr>
</tbody>
</table>
</details>

The training length of LFM2.5-350M is not published, so we
assumed 4,096 tokens. SFT, RL, failed runs and the larger models that wrote much of our training
data are not counted. [Method and sources](docs/training.md#training-efficiency)

## Architecture

[![Architecture of Karat-24K, a 247.7M parameter decoder with 24 blocks. From the bottom: token embedding, the first block, an addition from the n-gram memory, which reads the tokens, 9 more input blocks, 8 middle blocks that run twice with the same weights, a gate that mixes both passes, 6 output blocks, a final LayerNorm, and an output layer mixed with a copy head. All blocks have the same design. Each block adds learned weighted sums of earlier outputs, called depth reads, to the inputs of its attention and feed forward layers. Bars show the feed forward hidden size of each block, from 6,166 in block 0 down to 1,664 in block 13 and up to 7,158 in block 23. Side panels show global attention, used in 6 blocks, and Kimi Delta Attention, used in 18.](assets/karat24k-architecture.png)](assets/karat24k-architecture.png)

*All 24 blocks have the design of the large gold block. The 8 middle blocks run twice with the same weights, and a learned gate g mixes both passes. Depth reads (pink) let a block use the outputs of earlier blocks, the n-gram memory (teal) adds a vector looked up from the last tokens, and the copy head (blue) can repeat tokens from earlier in the text. Blocks are counted from 0.*

18 blocks use Kimi Delta Attention (linear attention for recurrence) and 6 use global softmax attention, with a 32,768-token context length, per-block MLP widths, depth reads, Engram n-gram tables and a copy head. Only the middle-block loop was compared on benchmarks. [Architecture details](docs/architecture.md).

## Quickstart

### Install

You need Python 3.12. Most data stages use Python 3.10 ([table](data/README.md#run)). Training needs CUDA GPUs, and RL and the code benchmarks need Linux for
their sandbox.

```bash
git clone https://github.com/RyanKim17920/karat24k
cd karat24k
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/train.txt     # training and inference
```

RL and distillation use `requirements/rl.txt`. Evaluation (`requirements/eval.txt`) and data (`requirements/data.txt`) need environments of their own,
because they pin other package versions.

### Run the model

```bash
hf download ryankim17920/karat-24k --local-dir karat-24k
python chat.py karat-24k                                    # interactive, /reset and /quit
python chat.py karat-24k --prompt "What is 17 * 23?"        # one answer
python chat.py karat-24k --no-reasoning                     # answer without a reasoning part
```

From Python:

```python
from karat.generate import generate, load_model
from karat.tokenizer import STOP_IDS, decode, encode_prompt, render_chat

model, tokenizer = load_model("karat-24k", device="cuda")      # or "cpu"
messages = [{"role": "user", "content": "What is 17 * 23?"}]
prompt = encode_prompt(tokenizer, render_chat(messages, reasoning=True))
[ids] = generate(model, [prompt], max_new_tokens=1024)
print(decode(tokenizer, [t for t in ids if t not in STOP_IDS]))
```

Pass multiple prompts to decode as a batch, and pass `temperature` and `top_p` to sample instead of greedy decoding (see [chat and tool format](docs/architecture.md#chat-format)). Weights take about 1 GB in fp32 plus decoding cache, and run on CPU or any PyTorch-supported CUDA GPU (tested on CPU, RTX 4090 and H100). On two H100 machines, `generate` runs around 75–100 tok/s for a single prompt and 500–700 tok/s total at batch size 8 (for replies of 300+ tokens; shorter replies are slower).

No custom kernels are required to chat. The fast KDA kernel in `karat/kernels/` activates automatically on H100-class GPUs (compute capability 9.x) and falls back to plain PyTorch elsewhere (`KARAT_KDA=torch` or `KARAT_KDA=kernel` overrides it). `transformers`, vLLM and llama.cpp are not supported.

### Train

Each stage has one config in `configs/` and one `torchrun` launcher in `scripts/`.

```bash
export DATA_DIR=/path/to/data RUN_DIR=/path/to/runs
NGPU=8 scripts/run_all.sh                          # all nine stages, from pretraining to distillation
scripts/run_all.sh --from pretrain --to sft        # or only a part of the chain
```

The [reproduction guide](docs/REPRODUCE.md) has the data, the stages, how to [start from a published checkpoint](docs/REPRODUCE.md#start-from-a-published-checkpoint),
what was tested and what cannot match the released run. Midtraining 2 cannot be rebuilt from public data.

### Evaluate

```bash
python -m eval.data                                              # downloads the benchmarks to $DATA_DIR/eval
python -m eval.generate --model karat-24k --out results/karat    # needs a GPU
python -m eval.score --out results/karat                         # needs Linux, runs the code answers in a sandbox
```

This covers the core benchmarks. `python -m eval.generate --help` lists the other tasks, including BFCL v4 (`--tasks bfcl4`).

**Use a machine without credentials** for evaluation, RL and distillation. They run programs that the model wrote. The sandbox limits them but is not a full
barrier, so use a disposable machine or container, as a normal user.

## Repository layout

| Path | Contents |
|---|---|
| `karat/`, `tokenizer/` | the model package with its GPU kernels, and the tokenizer |
| `train.py`, `chat.py` | training up to SFT, and command-line inference |
| `configs/`, `scripts/` | one config and one launcher per stage, `run_all.sh` for the whole chain, `eval.sh` |
| `rl/`, `agentic_sim/` | RLOO trainer, MOPD, rewards and sandbox, and our tool-use simulator |
| `data/` | data pipeline by stage, source licenses in `data/LICENSES.md` |
| `eval/`, `tests/` | evaluation harness, and tests for all parts |
| `requirements/` | pinned packages for training, RL, evaluation and data |
| `third_party/`, `THIRD_PARTY_NOTICES.md` | licenses and origin of adapted code |

## Uses and limitations

Built for research on small models, looped architectures and distillation, plus quick experiments on short math, Python functions and single-turn tool calls.

It still misses about 72% of MATH-500 and almost half of GSM8K, follows instructions worse than three of the four baselines, is unreliable over multi-turn tool use (and over-calls tools when none apply compared to LFM2.5-350M), and was only tested on simple fact retrieval at 32k context (n = 50). It had no dedicated safety training or safety evaluation. Add your own filtering before deploying, and don't use it for factual lookup without a source, long multi-turn agents, strict formatting, or anything where a wrong answer causes harm.

## License

- **Code:** [Apache-2.0](LICENSE). Adapted code from FlashQLA, flash-linear-attention, Muon, modded-nanogpt, Emerging-Optimizers, Engram, Open-Instruct,
  NeMo-Gym, the Google Research IFEval checkers and the LM Evaluation Harness, and puzzles from Reasoning Gym, are listed in
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Weights:** CC BY-NC-SA 4.0, for the release and all stage checkpoints. The license is non-commercial because midtraining 2 used GLUCOSE and LogiQA 2.0, which have non-commercial terms upstream.
- **Training data:** the sources keep their own terms, see [`data/LICENSES.md`](data/LICENSES.md), including those with unclear licenses.

## Citation

```bibtex
@misc{kim2026karat24k,
  title  = {Karat-24K: a 248M looped language model},
  author = {Kim, Ryan},
  year   = {2026},
  url    = {https://huggingface.co/ryankim17920/karat-24k}
}
```
