# Reproducing Karat-24K

This guide covers the training chain stage by stage: commands, inputs, outputs, hardware, starting points and known differences from the released
run. Run every command from the repository root.

> [!IMPORTANT]
> The released model was trained with separate code for each stage. The code here implements the same recipe and has **not** itself run the full training. A rerun will not give the
> same weights, and midtraining 2 cannot be rebuilt from public data with this repository. See [Limits](#limits) first.

- [Limits](#limits)
- [Setup](#setup)
- [Data](#data)
- [The nine stages](#the-nine-stages)
- [Run, stop and resume](#run-stop-and-resume)
- [Start from a published checkpoint](#start-from-a-published-checkpoint)
- [Evaluate](#evaluate)
- [How the released run differs from these configs](#how-the-released-run-differs-from-these-configs)
- [What was tested](#what-was-tested)
- [Open items](#open-items)

## Limits

- **Midtraining 2 data:** it is built from 35 source pools, and 32 of them have no build script here. Without these pools you cannot run
  `midtrain2_s1` or `midtrain2_s2` on the released data. To go on, [start SFT from the published `midtrain2-s2` checkpoint](#start-from-a-published-checkpoint).
- **Not byte for byte from public downloads:** Stage 0 (the base build and its extension under the pretraining files, the tokenizer corpus and one input of SFT) and
  midtraining 2. The pretraining files themselves are published with hashes, so you need Stage 0 for them only if you want to rebuild them.
  A full Stage 0 also needs a validation file that is not published, see [`data/README.md`](../data/README.md#stage-0).
- **Weights:** the random starting weights differ from those of the released run. Compiled kernels, the number of GPUs and resumed steps change low-order bits.
- **RL and distillation:** they sample from the model and score code in a sandbox with time limits, so two runs never see the same samples.
- **Scores:** expect a rerun to differ by more than the standard errors on the [evaluation page](evaluation.md#standard-errors). We have not measured by how much.

## Setup

You need Linux, Python 3.12 and CUDA GPUs for training. Inference also runs on a CPU.

```bash
pip install -r requirements/train.txt     # pretraining to SFT
pip install -r requirements/rl.txt        # RL and distillation, includes train.txt
python -m nltk.downloader punkt_tab       # data for the instruction-following rewards and IFEval
```

Evaluation (`requirements/eval.txt`, Python 3.12) and data need environments of their own. Data stages 00 to 04 and 08 use `requirements/data.txt` with
Python 3.10, and stages 05 to 07 use Python 3.12. [`data/README.md`](../data/README.md#run) lists the packages. The RL and evaluation
packages need a C compiler and the Python headers (`apt install build-essential python3.12-dev`), because one of them (`pycosat`) is built from source.

The KDA kernel is used only on H100-class GPUs (compute capability 9.x). Other GPUs run the same layer in plain PyTorch, which needs more memory in
training. We have not tested training without the kernel. `KARAT_KDA=torch` or `KARAT_KDA=kernel` sets it by hand.

Use GPUs with 80 GB. Every stage up to SFT trains on 32,768 tokens per forward pass. One sequence of that length peaked at 73.4 GB on an H100.

**Slow first step:** `torch.compile` works before the first step and again for every new context length. `train.py` uses the mode `default` with two
internal settings of PyTorch 2.15 that shorten this work. For a 1,024-token context on an H100 they cut it from about 14 to 7 minutes.

The released run used, up to SFT, `--compile-mode max-autotune-no-cudagraphs`. You can pass it to `train.py`, but on an 8-core H100 machine the
compilation had not finished after 42 minutes.

**Memory:** `scripts/launch.sh` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless you set the variable yourself. Without it, 8 sequences of
4,096 tokens ran out of memory on an 80 GB H100.

Every command below reads two folders:

```bash
export DATA_DIR=/path/to/data     # token files and prompt pools
export RUN_DIR=/path/to/runs      # checkpoints and logs, one folder per stage
```

**Disk:** the pretraining file has 76.65 GB. With the periodic copies that the configs keep, the checkpoints up to SFT need about 110 GB. This is an
estimate from the file sizes.

## Data

[`data/README.md`](../data/README.md) describes every build step. One script runs them in the right order:

```bash
DRY_RUN=1 bash data/build_all.sh                  # print the steps without running them
bash data/build_all.sh pretrain decon midtrain1   # run only these steps
POOLS=/path/to/pools PREP_SFT=/path/to/base_build/sft bash data/build_all.sh     # everything
```

| Training stage | Files in `$DATA_DIR` | Build steps | Can you get them? |
|---|---|---|---|
| all up to SFT | `pretrain/val.bin` (validation) | `pretrain` | yes, published |
| `pretrain` | `pretrain/train.bin` | `pretrain` | yes, published as `pretrain` in [`ryankim17920/golden-data`](https://huggingface.co/datasets/ryankim17920/golden-data) |
| `midtrain1` | `midtrain1/train.bin` | `midtrain1` | yes, from public downloads. The released file was rebuilt exactly. The scripts here ran for two of the five agentic sources |
| `midtrain2_s1`, `midtrain2_s2` | `midtrain2_s1/`, `midtrain2_s2/` | `midtrain2` | **no**, only with the source pools |
| `sft` | `sft/train.bin`, `sft/train_mask.bin` | `midtrain1`, `agentic_sim`, `sft` | the released files were rebuilt exactly, but not with the scripts here, whose full chain was never run. It also needs `PREP_SFT` from Stage 0 |
| RL | `rl/{math,code,if,agentic}/`, `agentic_sim/rl/` | `decon`, `rl_first`, `rl`, `agentic_sim` | yes, from public downloads and two recorded results, see [Open items](#open-items) |

- **Validation file only:** `FILES=val.bin bash data/stages/01_pretrain/download.sh` (34 MB).
- **`PREP_SFT`:** `bash data/build_stage0.sh base` writes it to `base_build/sft` in `$GOLDEN_DATA`. Its downloads were not pinned for the released data,
  so the result can differ.
- **SFT without its full inputs:** there is no published copy. `sft` in the dataset is **not** the SFT data of this model.

Every build step compares its files with recorded hashes and fails on a difference.

## The nine stages

```bash
NGPU=8 scripts/run_all.sh     # all nine, in this order
```

| # | Stage | Command | Starts from | Main output in `$RUN_DIR` | Published as |
|---:|---|---|---|---|---|
| 1 | Pretraining | `scripts/pretrain.sh` | random weights | `pretrain/final_full.pt` | `pretrain` |
| 2 | Midtraining 1 | `scripts/midtrain1.sh` | 1 | `midtrain1/final_full.pt` | `midtrain1` |
| 3 | Midtraining 2, stage 1 | `scripts/midtrain2_s1.sh` | 2 | `midtrain2_s1/final_full.pt` | `midtrain2-s1` |
| 4 | Midtraining 2, stage 2 | `scripts/midtrain2_s2.sh` | 3 | `midtrain2_s2/final_full.pt` | `midtrain2-s2` |
| 5 | SFT | `scripts/sft.sh` | 4 | `sft/final_ema.pt` | `sft` |
| 6 | Joint RL | `scripts/rl_joint.sh` | 5 | `rl_joint/final.pt` | `rl-joint-step75` |
| 7 | Math RL | `scripts/rl_math.sh` | 5 | `rl_math/final.pt` | `rl-math-step50` |
| 8 | Agentic and code RL | `scripts/rl_agentic_code.sh` | 5 | `rl_agentic_code/final.pt` | `rl-agentic-code-step50` |
| 9 | Distillation (MOPD) | `scripts/mopd.sh` | 6, with teachers from 5 to 8 | `mopd/final.pt` | the release |

The published names are folders in the [checkpoint repository](https://huggingface.co/ryankim17920/karat-24k-checkpoints). The release is in the [model repository](https://huggingface.co/ryankim17920/karat-24k). Stages 6 to 8 do not
depend on each other and can run at the same time on different GPUs.

Each launcher reads the config of the same name in `configs/`. The [training page](training.md#stages) has the steps, tokens, context, learning rates and hardware of
the released run.

### 1. Pretraining

```bash
NGPU=8 scripts/pretrain.sh
```

- **Reads:** `pretrain/train.bin`, and `pretrain/val.bin` every 250 steps.
- **Writes:** `final_full.pt` (weights and optimizer state) and `final_raw.pt` (weights in bf16). This stage keeps no running average (EMA).
- **Optimizer:** MuonH for matrices and AdamW for the rest, 524,288 tokens per step. The stages up to SFT share both.

### 2. Midtraining 1

```bash
NGPU=8 scripts/midtrain1.sh
```

- **Reads:** `midtrain1/train.bin` and `$RUN_DIR/pretrain/final_full.pt`.
- **Writes:** as in pretraining, plus `final_ema.pt`. The EMA starts here.
- **KDA caps:** the first step fixes an upper limit for the decay rates of each KDA layer. Later stages read these caps from the full state.

### 3 and 4. Midtraining 2

```bash
NGPU=8 scripts/midtrain2_s1.sh
NGPU=8 scripts/midtrain2_s2.sh
```

- **Reads:** `midtrain2_s1/train_{2k,4k}.bin`, then `midtrain2_s2/train_{8k,16k,32k}.bin`. You need the source pools for these files.
- **Stage 1** adds the loop over blocks 10 to 17. The new parameters start at their init with an empty optimizer state.
- **Stage 2** extends the context to 32k with NTK-scaled RoPE.

### 5. SFT

```bash
NGPU=8 scripts/sft.sh
```

- **Reads:** `sft/train.bin` and `sft/train_mask.bin`, one pass in file order. Only assistant tokens carry loss.
- **Keeps** the optimizer state and the EMA of midtraining 2. The RL stages start from `sft/final_ema.pt`.

### 6 to 8. RL

```bash
scripts/rl_joint.sh            # 2 GPUs, stops at step 75
scripts/rl_math.sh             # 2 GPUs, stops at step 50
scripts/rl_agentic_code.sh     # 2 GPUs, stops at step 50
```

- **Method:** on-policy RLOO with 128 prompts per step, fp32 weights and frozen n-gram tables.
- **Hints:** on in all three configs (`hint`), off for distillation. A prompt that failed in every sample and has a usable reference solution leaves the
  normal draws. It is tried again with the first 30 to 60% of the reference as the start of the answer, which gets no loss. About an eighth of the prompts
  per domain (`hint_frac`) go to such retries. One success without a hint returns the prompt to the normal draws. See `rl/hint_lane.py`.
- **Reads:** `sft/final_ema.pt` and the pools of its own domains.

  | Run | Pools in `$DATA_DIR` |
  |---|---|
  | `rl_joint`, `mopd` | `rl/math`, `rl/code`, `rl/if`, `rl/agentic`, `agentic_sim/rl` |
  | `rl_math` | `rl/math` |
  | `rl_agentic_code` | `rl/code`, `rl/agentic`, `agentic_sim/rl` |

- **Writes:** `panel/step_<N>.pt` every 25 steps, `rolling.pt`, `final.pt` and `logs/`.
- **Steps:** `steps` in each config is the step that the release used. The learning rate does not decay, so a longer run is no different up to that step.
- **Early end:** a stop rule can end a run before that step. `final.pt` then has the weights of the last step, and `STOPPED` has the reason. `run_all.sh`
  goes on only after you delete `STOPPED`.
- **Checks first:** each launcher tests the packages, the sandbox, the rewards and the pools of its config, and stops with exit code 2 if a check fails. To
  run only the checks: `python -m rl.rewards.preflight --config configs/rl_math.json`.

**The sandbox.** RL, distillation and the code benchmarks run programs that the model wrote. Landlock and seccomp close the network and all files outside a
work folder. There is no separate user, process or mount namespace, so a kernel bug is an escape. Use a disposable machine or container without
credentials, as a normal user. Known hole: a solution can read the file with its tests, print the end marker and pass. The released run had it too.
Another limit: a program that exits with code 97 looks like a failed lockdown. It raises `SandboxUnavailable` and stops the RL or scoring run.

### 9. Distillation (MOPD)

```bash
scripts/mopd.sh          # 4 GPUs, stops at step 50
```

- **Student:** joint RL at step 75. Each step has 128 prompts with 4 samples each.
- **Teachers:** math RL step 50 for math, agentic and code RL step 50 for code and tool use, joint RL step 75 for instruction following.
- **Anchor:** 30% of the math, code and tool-use prompts are distilled toward the SFT model instead, about 24% of all prompts.
- **Result:** `$RUN_DIR/mopd/final.pt` corresponds to the released `model.pt`.

## Run, stop and resume

```bash
scripts/run_all.sh --from rl_joint                 # start at a later stage
scripts/run_all.sh --from pretrain --to sft        # only a part of the chain
```

`run_all.sh` skips finished stages, resumes an interrupted one and ends at the first stage that does not finish.

- **GPUs:** `NGPU` sets the GPUs per node up to SFT (default: all visible). In `run_all.sh`, RL uses `RL_NGPU` (default 2) and distillation `MOPD_NGPU`
  (default 4). A launcher of its own reads `NGPU`.
- **Two nodes:** run the same command on both, with `DATA_DIR` on each node and `RUN_DIR` on shared storage. RL and distillation run on node 0 only.

  ```bash
  NGPU=4 NNODES=2 NODE_RANK=0 MASTER_ADDR=node0 MASTER_PORT=29500 scripts/pretrain.sh     # on node 0
  NGPU=4 NNODES=2 NODE_RANK=1 MASTER_ADDR=node0 MASTER_PORT=29500 scripts/pretrain.sh     # on node 1
  ```

- **Stop:** press Ctrl-C, send SIGTERM to the launcher or create `$RUN_DIR/<stage>/SAVE_AND_EXIT`. The run saves `rolling.pt` and exits.
- **Resume:** run the same command again. After a crash the launcher restarts by itself, twice by default (`RETRIES`).

| Exit code | Meaning |
|---:|---|
| 0 | finished |
| 1 | failed on every attempt |
| 2 | RL only: a check before the start failed |
| 3 | ended by the validation gate or an RL stop rule. The reason is in `$RUN_DIR/<stage>/STOPPED` |
| 4 | saved before the end |
| 64 | wrong arguments of `run_all.sh` |

To continue after the gate, read `STOPPED`, decide whether the reason is harmless and delete the file. A run refuses to resume after a change of its
data, optimizer or schedule settings. The gate settings can change.

## Start from a published checkpoint

The five folders from `pretrain` to `sft` have a `state_full.pt` with the optimizer state (2.30 GB for `pretrain`, 3.29 GB for the others). The RL and MOPD
folders have weights only. The `hf` command comes with `requirements/train.txt`.

```bash
hf download ryankim17920/karat-24k-checkpoints --local-dir karat-24k-checkpoints                    # everything
hf download ryankim17920/karat-24k-checkpoints --local-dir karat-24k-checkpoints --include "sft/*"  # or one folder
K=$PWD/karat-24k-checkpoints
```

Use absolute paths, as `K` does. The launchers change to the repository root.

### Midtraining 1 to SFT

| To run | Command |
|---|---|
| Midtraining 1 | `scripts/midtrain1.sh --init $K/pretrain/state_full.pt` |
| Midtraining 2, stage 1 | `scripts/midtrain2_s1.sh --init $K/midtrain1/state_full.pt --kda-caps configs/kda_caps.json` |
| Midtraining 2, stage 2 | `scripts/midtrain2_s2.sh --init $K/midtrain2-s1/state_full.pt --kda-caps configs/kda_caps.json` |
| SFT | `scripts/sft.sh --init $K/midtrain2-s2/state_full.pt --kda-caps configs/kda_caps.json` |

**Why `--kda-caps`:** the published full states do not contain the KDA caps of midtraining 1. `configs/kda_caps.json` has the 18 values of the released run.
Without it, these three stages stop with an error before the first step, and the launcher gives up after its restarts. Midtraining 1 sets its own caps and needs
no file.

To run the rest of the chain, put the published state where `run_all.sh` expects a finished stage, and set `KDA_CAPS` for all stages:

```bash
mkdir -p $RUN_DIR/midtrain2_s2
ln -s $K/midtrain2-s2/state_full.pt $RUN_DIR/midtrain2_s2/final_full.pt
KDA_CAPS=configs/kda_caps.json scripts/run_all.sh --from sft
```

Leave `KDA_CAPS` unset when the chain starts at `pretrain` or from the published `pretrain` state. Midtraining 1 then sets new caps, and a stage stops with an
error if the file disagrees with the caps in its starting state.

The [training page](training.md#saved-training-states) says what these files hold.

### RL and distillation

The configs read weights from fixed places in `$RUN_DIR`. Link the published files there:

```bash
place() { mkdir -p "$(dirname "$RUN_DIR/$2")"; ln -s "$K/$1" "$RUN_DIR/$2"; }
place sft/model_ema.pt                  sft/final_ema.pt                         # for RL and MOPD
place rl-joint-step75/model.pt          rl_joint/final.pt                        # the other three only for MOPD
place rl-math-step50/model.pt           rl_math/final.pt
place rl-agentic-code-step50/model.pt   rl_agentic_code/final.pt
```

Then run one launcher, for example `scripts/rl_math.sh` or `scripts/mopd.sh`. With `run_all.sh`, name the first stage (`--from rl_joint` or `--from mopd`),
because the link to the SFT weights does not mark that stage as finished.

## Evaluate

```bash
hf download ryankim17920/karat-24k --local-dir karat-24k
scripts/eval.sh karat-24k results/karat                                    # download, generate, score, print the table
python -m eval.generate --model karat-24k --out results/karat              # or the single steps, after python -m eval.data
python -m eval.score --out results/karat
python -m eval.report results/karat
```

**Use a machine without credentials.** Scoring runs programs that the model wrote. Use a disposable machine or container, as a normal user. The limits of
the sandbox are listed under [RL](#6-to-8-rl).

Generation needs a GPU. Scoring runs code answers in the sandbox and needs Linux. `LIMIT=5 scripts/eval.sh ...` is a quick test. The script runs the core
benchmarks and BFCL v4 by default. `TASKS=all` adds the multi-turn environments, whose items come from the data steps `agentic_sim` and `environments`.

A model folder needs weights, `model_config.json` and the tokenizer. The folders of the checkpoint repository have no tokenizer, and your own stages write only
weights. This makes a folder from your own run:

```bash
mkdir -p my-model
cp configs/model.json my-model/model_config.json
cp tokenizer/tokenizer.json my-model/
ln -s $RUN_DIR/mopd/final.pt my-model/model.pt
scripts/eval.sh my-model results/my-model
```

`configs/model.json` fits the models from `midtrain2_s2` on. Earlier stages have other loop or RoPE settings, so take `model_config.json` from the published
folder of the same stage. `python chat.py my-model` also works with such a folder.

The [evaluation page](evaluation.md) has the scores, the settings and the known problems of the scorers.

## How the released run differs from these configs

### Pretraining and midtraining 1

- **One run:** the released run was a single run of 92,232 steps. Here it is two stages, so validation and periodic copies count from the start of each stage.
- **Resume:** the validation gate stopped the run at step 73,501, shortly after the switch to the midtraining data. It resumed from step 73,510 with a
  looser gate. Nothing was rolled back and no data was skipped. `configs/pretrain.toml` has the first gate and `configs/midtrain1.toml` the looser one.

### Midtraining 2

- **Resume:** stage 1 resumed once, from step 2,870.

### RL

- **Batch size at the start:** the first three to five steps of each run trained on more or fewer prompts than 128, up to 1,164. Here it is 128 from step 1.
- **Resumes:** joint after steps 5, 35 and 55, math after 3 and 35, agentic and code after 5 and 40.
- **Source mix:** the limits on easy and hard sources and the target pass rate applied only from step 36 (joint and math) or 41 (agentic and code). Here they
  apply from step 1.
- **Instruction-following reward:** in the joint run, end-of-text markers are removed before scoring only after step 55. The stored pass rates of 23,232
  prompts were reset at that step. Here the markers are removed from step 1 and nothing is reset.
- **Choice of steps:** the runs went past the published steps, to 74 (agentic and code) and 94 (joint and math). The published steps were chosen from
  evaluations.

### Distillation

- **Sampling at the start:** the first two steps used the sampling settings of the joint RL run, which draw more rollouts than are trained on.
- **Choice of the step:** the run went to step 75. Step 50 is the release, see [how it was chosen](evaluation.md#the-release-scores).

### Code

- **Copy head:** plain PyTorch here, fused GPU kernels in the released run. It is slower here. MuonH is not compiled here.
- **Gate:** the gradient-norm rule is checked at every step, not every 50. A gradient that is not finite stops every stage.
- **RL decoding:** plain PyTorch without compiled graphs, so it is slower. Code answers are scored after decoding and not during it.
- **RL resume:** prompts already chosen for the next step are kept. The released run lost them.
- **Pools:** a missing pool is an error. The released run dropped the domain.
- **Special tokens in RL text:** if a prompt contains the text of a special token, such as `<|endoftext|>` or `<|bos|>`, it is encoded as plain text. The
  released run turned it into the control token.

## What was tested

No full stage has been run with this code. Nothing was run with NCCL or on more than one GPU. The [GPU tests](#gpu-tests) come after this table.

| Part | What ran | Result |
|---|---|---|
| Stages 1 to 5 | all five in order on a CPU, with a tiny model and made-up tokens (`tests/train`) | pass |
| Stop and resume | the same tests, at six points in five stages | every loss and tensor equal to the uninterrupted run |
| Several processes | 1 and 2 CPU processes (gloo), also changing the number at a resume | losses agree within 0.2% |
| Optimizer | 4 steps against the training code of the release at a tiny size | bit-equal |
| Schedules and data order | learning rates at all 106,228 steps, window orders at full size, against the same code | equal |
| Published `state_full.pt` files | the four starting points above loaded into the next stage at full size on a CPU, without a training step | load in safe mode. The three stages that need the caps refuse to start without them |
| Published RL and SFT weights | linked as above, then every path in the four RL configs loaded on a CPU | load |
| RL and MOPD trainers | 5 steps against the RL code of the release with the same tiny model and samples | same samples, metrics within 1e-6 |
| RL resume | RLOO and MOPD with 1 and 2 CPU processes | bit-equal |
| Rewards, sandbox and trainers | all of `tests/rl` in one environment (`requirements/rl.txt`) in Linux containers, on aarch64 and x86_64, without a GPU | pass. The one skipped test is for systems other than Linux |
| Checks before RL | `scripts/rl_math.sh` on Linux (aarch64) in a container, with a made-up pool and a placeholder for the trainer | pass. Not run on the real pools |
| `run_all.sh` | order, skipping, resuming and `KDA_CAPS`, with tiny stages and placeholders | pass |

Run the tests with `python -m pytest` in the RL environment (`requirements/rl.txt`, which includes `train.txt`) with the NLTK data. They need no training
data. The sandbox tests need Linux. A few evaluation tests need `requirements/eval.txt`: run `python -m pytest tests/eval` there. One test needs a GPU and
checks that compiled attention equals the uncompiled one. In a container with a CPU limit, set `OMP_NUM_THREADS` to the number of CPUs you have.
Otherwise the model tests can take many minutes instead of 25 seconds.
In one Linux container, two sandbox tests, `test_signals_to_others_are_refused` and `test_worker_kills_an_escaped_daemon`, failed as uid 1001 with
the GPU visible or hidden, and in one of those runs `fork` failed with EAGAIN. As uid 54321 in the same container, 31 sandbox tests passed and 1
was skipped. If these two fail for you, run them as another user.

### GPU tests

On one H100 with 80 GB, except where noted, with the released weights. The speeds are approximate, because other tests shared the machine.

| What ran | Result |
|---|---|
| KDA kernels against those of the release code, forward and backward, 32 cases with 64 to 8,192 tokens | bit-identical |
| Model against the release code, log-probabilities of 31,880 tokens in bf16 | mean difference 0.024, the same as the release code against itself with longer padding. The most likely token agrees for 98.8% |
| The same with KDA in plain PyTorch instead of the kernel, also on an RTX 4090 | mean difference 0.024, 98.8% agree |
| KDA kernel, one sequence of 4,096 tokens | 0.66 ms forward and 1.39 ms with backward, the release code 0.65 and 1.43. Plain PyTorch 33 and 150 ms |
| Compiled against uncompiled training step, 4 sequences of 1,024 tokens | loss 2.5606 and 2.5607. Gradients differ by 2.6%, two uncompiled runs by 0.6% |
| Compiled training step, one sequence of 32,768 tokens | 2.8 s, 73.4 GB peak. The loss fell from 1.588 to 1.568 in 6 optimizer steps on the same batch |
| Cached decoding, 300 greedy tokens for 4 prompts in fp32 | the same text alone and in a batch of 4. In bf16 the texts differ after some tokens, as rounding depends on the batch |
| Decoding speed in bf16, replies of 300 to 1,024 tokens | about 75 to 100 tokens per second for one prompt on two machines, 500 to 700 in total for 8 prompts, and about 135 for one prompt with `loop_k=1`. Short replies are slower |

These ran on one H100 PCIe with 80 GB and 8 CPU cores, in the compile mode `default` with the two settings of "Slow first step":

| What ran | Result |
|---|---|
| `train.py` through `scripts/launch.sh`, `midtrain2_s1` from the published `midtrain1` state with the caps file: 2 steps, validation, save, stop, resume, 2 steps | losses 1.685, 1.652, then 1.583, 1.631 after the resume. 22.7 s per step (23,100 tokens per second), 73.9 GB peak. First step after 5.7 minutes, 45 s with a warm cache |
| 8 sequences of 4,096 tokens with the loop | 21,000 tokens per second, 73.9 GB peak. Out of memory without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| 32 sequences of 1,024 tokens without the loop, pretraining settings from random weights | 67,700 tokens per second, 71.0 GB peak, loss 10.56 |
| RL: `scripts/rl_math.sh` as a normal user, 2 steps with 8 made-up prompts, at most 512 new tokens | rewards 0.58 and 0.49, mismatch KL 7e-4 and 5e-4, 54 s for the second step |

GB in both tables means 2^30 bytes.

Not tested on a GPU:

- The compile mode `max-autotune-no-cudagraphs` in a full step.
- Full forward passes of 8,192 and 16,384 tokens per sequence, midtraining 1 (2,048 tokens without the loop), and SFT and midtraining 2, stage 2 through
  `train.py`.
- A resumed run against an uninterrupted one on a GPU. Both parts ran and the loss stayed in the same range, but they were not compared.
- More than one GPU.
- Training without the KDA kernel.
- RL beyond two small steps on math, and RL on the real pools, with the other domains, or with a save and a resume. Distillation.

## Open items

- **Data stage 07 (RL pools):** the build from public downloads gave all eight released pools with the recorded sha256. One metadata key of the
  GSM8K items has another name here than in that build, so `math/train.jsonl` has no recorded hash, only a size. Two things in the build are recorded
  results and cannot be repeated: the removal of prompts that overlap with our SFT and midtrain data, and the sampling of the backfill. The
  validation of the code prompts was not repeated. 14,443 of the 31,160 code prompts of the backfill never had a validated reference solution.
