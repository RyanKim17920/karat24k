# 00_tokenizer: the 32,768-entry tokenizer

Output: `tokenizer/tokenizer.json` (2,317,910 bytes, sha256
`f302701771ffc9f25899ab0542ccb4301ae42643e7e78ddc9caef79aebd810e3`), the same file as
`tokenizer/tokenizer.json` in the dataset `ryankim17920/golden-data`. Every later stage loads it.

Byte-level BPE with 32,768 ids: 256 bytes, 32,496 merges and 16 special or added tokens (`<|endoftext|>` = 32752 up to
`<|reserved_7|>` = 32767). The pre-tokenizer is the GPT-4 / Llama-3 regex with single-digit splitting. There is no normalizer.

## What `build.sh` runs

1. `check_corpus.py` checks that the three GPT-2-tokenized train bins of the extended build match the sha256 values in `expected.json`.
2. `tokenizer/train_bpe.py` draws a seeded sample (`np.random.default_rng(1234)`, values in `tokenizer/recipe.json`) of 626 / 171 / 114 windows of 2,000,000
   GPT-2 tokens from the pretrain / midtrain / sft bins. Windows start in the first 90% of each bin. Every document that starts in
   a window is decoded to UTF-8 (38 documents needed `errors=replace`) and split on the five chat markers, which are kept out of
   the merge statistics. Hugging Face `BpeTrainer` then trains 48,880 merges with `min_frequency=2`.
   The sample has 1,893,355 documents and 7,429,111,792 bytes of text.
3. `tokenizer/build_tok.py` keeps the first 32,496 merges and appends the 16 specials. The five chat markers are non-special added tokens.
4. `compare.py` checks the sha256 of `raw.json` and `tokenizer.json`, the merge list, the vocabulary and the sample statistics.

```bash
DATA_DIR=/path/to/data EXTENDED_BUILD=<dir with {pretrain,midtrain,sft}/train.bin> bash data/stages/00_tokenizer/build.sh
```

It writes to `$DATA_DIR/_work/00_tokenizer`. Later stages do not read that copy. They use the tokenizer in this repository.

16 threads, about 9 minutes including hashing the 113 GB corpus, with tokenizers==0.22.2, tiktoken==0.12.0 and numpy 2.2.6.

## Verification (2026-12-12)

A full rebuild from the recorded corpus gave byte-identical `raw.json` and `tokenizer.json`. The released tokenizer was trained with 32 threads and
the rebuild used 16, so the thread count did not change the result.

## Limits

- **The corpus is not published.** It is the extended build of Stage 0, GPT-2-tokenized (82.2 / 23.1 / 8.3 GB, folder `extended_build`).
  The `data/base/` scripts rebuild it from public sources (Stage 0 in `data/README.md`), but those downloads were not pinned to
  revisions. An exact retrain is therefore only guaranteed with the same corpus. Nothing else depends on retraining, because
  the tokenizer itself is published and pinned by hash.
- The SFT part of the corpus lists `allenai/tulu-3-sft-mixture` among its sources, and its card names one subset as
  CC-BY-NC-4.0. Text from it probably entered the merge counts. No later stage trains on that dataset.
  See `data/LICENSES.md`.
