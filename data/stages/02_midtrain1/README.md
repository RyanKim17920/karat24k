# 02_midtrain1: midtrain-1 data

Output: `$DATA_DIR/midtrain1/{train.bin, train_docsrc.npy, val.bin, val_docsrc.npy, fim_map.json}` with 32k token ids (uint16, EOS 32752 after
every document). `configs/midtrain1.toml` reads `train.bin`. The script also writes
`midtrain1_used_ids.json` there, which stage 04 reads. Hashes are in `expected.json`.

The file is the public golden-data `midtrain` with part of its interior replaced:

- The first 1,607 documents and every document from number 28,924,375 on are kept byte for byte at the same offsets.
- In between, 520,066 `synth_gen` and `finephrase_mt` documents (467.4M tokens) and 894 documents flagged by a final rescan are removed.
- 636,536 agentic and instruction-following documents (468,447,178 tokens, 4.67%) are inserted at random positions.
- 12 removed documents are put back so that the length stays exactly 10,031,912,797 tokens.

## Recipe

`DATA_DIR=<dir> bash build.sh`, with tokenizers 0.22.2, tiktoken 0.12.0 and numpy 2.2.6. The newest tokenizers release (December 2026) removed a
call that these scripts use.

1. Download the base (`ryankim17920/golden-data`, revision in `data/common/golden_data.py`) and five agentic sources. `sources.lock.json` pins every
   source file by revision and sha256. The multi-turn file of Nemotron-SFT-Instruction-Following-Chat-v4 is used only up to byte 8e9 of 54 GB.
2. `build_pool.py`: parse the records with `agentic_format.py`, render them, remove exact duplicates, keep those of at most 2,048 tokens.
3. `apply_decisions.py`: drop the documents that the decontamination removed. `decisions/removed_raw_*.npy` holds their ids.

   | source | removed | kept |
   |---|---|---|
   | nemotron_agentic_v4 | 89,458 | 187,667 |
   | nemotron_if_chat_v4 | 40,408 | 417,477 |
   | nemotron_math_v4_tir | 1,112 | 2,319 |
   | ukisai_qwen38_agent | 81 | 1,576 |
   | nemotron_terminal_pivot | 4 | 30 |

4. `merge.py` and `tok32k.py`: one pool, and the 32k length of each of the 4 render variants.
5. `plan.py`: choose and place the inserted documents (seed 31, 4 epochs, one render variant per epoch, set in `recipe.json`). `decisions/excl_doc.npy` (894
   base documents) and `decisions/excl_rec.npy` (23 agentic records) are the result of repeating the decontamination on the assembled
   file until a pass removed nothing.
6. `assemble.py`: copy the base documents, tokenize the inserted ones, write `train.bin`.

The files in `decisions/` are sorted integer ids. They contain no text.

`DECON_RERUN=1` runs the decontamination rules instead of reading `decisions/`. It needs the output of `../08_decon` in
`$DATA_DIR/decon` or `$DECON_OUT`. `decon_agentic.py` lists
the rules. The MiniLM model must be in the local Hugging Face cache.

## Verification (2026-12-12)

The full chain from fresh public downloads gave the released `train.bin`, `train_docsrc.npy`, `val.bin` and `val_docsrc.npy` byte for byte.
That run did not use the exact scripts in this folder, which differ in paths and names. With the scripts here, the raw and clean
pools of `ukisai_qwen38_agent` and `nemotron_terminal_pivot` were rebuilt on 2026-12-15 and match `expected.json`. The other sources, the
merge, the plan and the assembly were not run with them.

Known differences in intermediate files, with no effect on tokens:

- `nemotron_agentic_v4`: the metadata of the released pool differs, so `records.jsonl` and `merge.json` have other hashes.
- `agentic_all/records.jsonl` has no recorded hash, because the pool names in its `src_pool` field differ from the released build. `check_pools.py` says so.

Re-running the decontamination reproduced `ukisai_qwen38_agent` and `nemotron_terminal_pivot` exactly. It did not reproduce
`nemotron_math_v4_tir`, because one benchmark dataset was missing from the cache. The other two sources were not reported as re-run.
Use the stored decisions for an exact rebuild.
