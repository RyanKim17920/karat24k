# Third-party notices

This repository is Apache-2.0 (see LICENSE). The files below contain code copied or adapted from other projects. Every such file names its source in the header, and files copied from upstream keep the original header. The license texts are in `third_party/`, copied unchanged from upstream.

## 1. IFEvalG constraint checkers

- Files: `rl/rewards/ifevalg/__init__.py`, `instructions.py`, `instructions_util.py`, `instructions_registry.py`
- Upstream: allenai/open-instruct, `open_instruct/IFEvalG` (https://github.com/allenai/open-instruct). The code goes back to the Google Research IFEval checkers.
- License: Apache-2.0. Text: `third_party/open-instruct-LICENSE`. Upstream ships no NOTICE file.
- Copyright, as in the file headers: "Copyright 2024 The Google Research Authors."
- Changes: `instructions.py` and `instructions_registry.py` have one changed import line (`open_instruct.IFEvalG` became `rl.rewards.ifevalg`) and a MODIFIED note in the header. `instructions_util.py` is identical to upstream. Checked by diff against upstream main on 2026-12-16.

## 2. NeMo-Gym verifier ports

- File: `rl/rewards/nemo_verifiers.py`
- Upstream: NVIDIA-NeMo/Gym, `resources_servers/` (https://github.com/NVIDIA-NeMo/Gym): `format_verification/app.py`, `structured_outputs/app.py`, `calendar/utils.py`
- License: Apache-2.0. Text: `third_party/NeMo-Gym-LICENSE`. Upstream ships no NOTICE file.
- Copyright: "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved." in `format_verification/app.py`, and the same line with the year 2025 in the other two files. Our file header joins them as 2025-2026.
- Changes: the checks were rewritten as plain functions (MODIFIED note in the header).
- Related: `eval/workplace.py` does not contain NeMo-Gym code. It downloads the workplace_assistant tools, tables and verifier (Apache-2.0) from a pinned NeMo-Gym commit at run time and checks their hashes. `eval/open_envs.py` mimics the behaviour of the NeMo-Gym reasoning_gym server and does not copy its code.

## 3. IFEval instruction checkers (evaluation)

- Files: `eval/scoring/ifeval/__init__.py`, `instructions.py`, `instructions_util.py`, `instructions_registry.py`, `checker.py`
- Upstream: EleutherAI/lm-evaluation-harness, `lm_eval/tasks/ifeval` (https://github.com/EleutherAI/lm-evaluation-harness). The code is the Google Research IFEval implementation (https://github.com/google-research/google-research, `instruction_following_eval`).
- License: Apache-2.0 for the instruction code, per its headers. Text: `third_party/google-research-LICENSE`. The harness itself is MIT, and so is `checker.py`: `third_party/lm-evaluation-harness-LICENSE`.
- Copyright, as in the file headers: "Copyright 2023 The Google Research Authors." The harness license line is "Copyright (c) 2020 EleutherAI".
- Changes: one import line in `instructions.py` and one in `instructions_registry.py` (absolute `lm_eval` imports became relative). `instructions_util.py` is identical to upstream. Checked by diff against upstream main on 2026-12-15. `checker.py` is `utils.py` of the harness with a docstring, a relative import and without the function `agg_inst_level_acc`. Checked the same way on 2026-12-16.

## 4. FlashQLA

- Files: `karat/kernels/recurrent_forward.py`, `recurrent_backward.py`, `chunk_backward.py`, and the operator in `karat/kernels/__init__.py`
- Upstream: QwenLM/FlashQLA, `flash_qla/ops/gated_delta_rule/chunk/hopper/` (`fused_fwd.py`, `fused_bwd.py`) (https://github.com/QwenLM/FlashQLA)
- License: MIT. Text: `third_party/FlashQLA-LICENSE`.
- Copyright: "Copyright (c) 2026 Qwen, Alibaba" in the license, "Copyright (c) 2026 The Qwen team, Alibaba Group." in the source files.
- Changes: adapted from Gated DeltaNet to Kimi Delta Attention. The decay is per channel, so the gated factors and the score matrix are inputs and not formed in the kernel. The backward pass is split into a recurrence and a part that runs per chunk.

## 5. flash-linear-attention

- Files: `karat/kernels/intra_forward.py`, `karat/kda.py`, the gradients of the chunk-local factors in `karat/kernels/chunk_backward.py`, and the operator in `karat/kernels/__init__.py`
- Upstream: fla-org/flash-linear-attention, `fla/ops/kda/`, `fla/ops/utils/solve_tril.py` and `fla/layers/kda.py` (https://github.com/fla-org/flash-linear-attention)
- License: MIT. Text: `third_party/flash-linear-attention-LICENSE`.
- Copyright: "Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li"
- Changes: the kernels were rewritten for chunks of 64 tokens. The matrix inverse keeps the upstream method of forward substitution on 16 x 16 blocks and a block merge. The layer keeps the projections, the initialisation and the gates, and adds document starts and a decoding cache.

## 6. Muon

- File: `karat/optim.py` (`orthogonalize` and its coefficients)
- Upstream: KellerJordan/Muon, `muon.py` (https://github.com/KellerJordan/Muon)
- License: MIT. Text: `third_party/Muon-LICENSE`.
- Copyright: "Copyright (c) 2024 Keller Jordan"
- Changes: shortened, and works on batches of matrices.

## 7. Emerging-Optimizers

- File: `karat/optim.py` (the update of `MuonH`)
- Upstream: NVIDIA-NeMo/Emerging-Optimizers, `weight_update_hooks/hyperball.py` and `orthogonalized_optimizers/muon_hyperball.py` (https://github.com/NVIDIA-NeMo/Emerging-Optimizers)
- License: Apache-2.0. Text: `third_party/Emerging-Optimizers-LICENSE`. Upstream ships no NOTICE file.
- Copyright: "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved." in `hyperball.py`, and the same line with the year 2025 in `muon_hyperball.py`
- Changes: the code was changed. Each matrix keeps its own initial norm instead of one fixed radius, matrices of the same shape are updated together, and the work is divided between processes.

## 8. modded-nanogpt

- Files: `karat/ngram.py` (row and sign hashes), `karat/attention.py` (QK-norm, value embedding and its gate), `karat/copy_head.py` (copy slot, query gain, sink key and ramp)
- Upstream: KellerJordan/modded-nanogpt, `track_1_short/` and, for the copy head, pull request 379 by Nathan Godey, which was open when we read it (https://github.com/KellerJordan/modded-nanogpt)
- License: MIT. Text: `third_party/modded-nanogpt-LICENSE`.
- Copyright: "Copyright (c) 2024 Keller Jordan"
- Changes: `ngram.py` uses the hash multipliers of the upstream table for its first head and adds a second head. `attention.py` and `copy_head.py` follow the upstream design. Their code is our own, and we found no copied lines.

## 9. DeepSeek Engram

- File: `karat/ngram.py` (the gate and the convolution in `inject`)
- Upstream: deepseek-ai/Engram, `engram_demo_v1.py` (https://github.com/deepseek-ai/Engram)
- License: Apache-2.0. Text: `third_party/Engram-LICENSE`. Upstream ships no NOTICE file.
- Copyright: "Copyright (c) 2023 DeepSeek"
- Changes: the code was changed. It has one gate per token and no hyper-connections, and its own hashing and projections.

## 10. Reasoning Gym (generated puzzles)

- File: `data/stages/06_environments/pinned/rg_heldout_600.jsonl.gz`, 48 puzzles with answers from the tasks `isomorphic_strings`, `knight_swap`, `list_functions` and `ransom_note`
- Upstream: open-thought/reasoning-gym, version 0.1.25 (https://github.com/open-thought/reasoning-gym)
- License: Apache-2.0. Text: `third_party/reasoning-gym-LICENSE`. Upstream has a `NOTICE.txt` for code it took from others. It does not name these four tasks.
- Copyright: the upstream license file names no holder.
- Changes: the puzzles were generated with the package and put in our prompt format. No code of the package is in this repository. `requirements/rl.txt` and `requirements/eval.txt` install it.

## 11. Re-implementations (no copied code known)

- `eval/scoring/bfcl_ast.py` is written after the BFCL AST checker of ShishirPatil/gorilla (Apache-2.0, https://github.com/ShishirPatil/gorilla). The file gives no sign of copied code. No license text is shipped for it.

## Papers

The model and the optimizer use ideas from these papers.

- Kimi Linear: An Expressive, Efficient Attention Architecture. arXiv 2510.26692. Kimi Delta Attention in `karat/kda.py`.
- Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization. arXiv 2606.16899. MuonH in `karat/optim.py`.
- Copy-Paste Language Models. arXiv 2610.19247. `karat/copy_head.py`.
- Depth Memory. arXiv 2610.18809. The idea to add depth reads only to the inputs of a layer, in `karat/depth_reads.py`.
- Scalable-Softmax Is Superior for Attention. arXiv 2501.19399. SSMax in `karat/attention.py`.
- Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. arXiv 2505.06708. The output gate in `karat/attention.py`.
- Exclusive Self Attention. arXiv 2603.09078. `remove_own_value` in `karat/attention.py`.
- Round and Round We Go! What makes Rotary Positional Encodings useful? arXiv 2410.06205. The partial RoPE in `karat/attention.py`.
- Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models. arXiv 2601.07372. The Engram gate in `karat/ngram.py`.
- Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling. arXiv 2501.16975. The table split into hash heads in `karat/ngram.py`.

## Note

`third_party/open-instruct-LICENSE` also contains the upstream license parts for Open-Reasoner-Zero and OpenRLHF. No file in this repository was identified as taken from either.
