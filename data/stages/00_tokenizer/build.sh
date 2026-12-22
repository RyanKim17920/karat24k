#!/usr/bin/env bash
# data/stages/00_tokenizer/build.sh -- rebuild the Karat-24K / golden-data tokenizer (32,768-entry byte-level BPE).
#
# usage: DATA_DIR=<dir> [EXTENDED_BUILD=<dir with the GPT-2 bins>] [PY=python] [SAMPLE=1] bash data/stages/00_tokenizer/build.sh
#   EXTENDED_BUILD  directory holding the GPT-2 bins of the extended build of Stage 0, {pretrain,midtrain,sft}/train.bin (the training corpus, see
#              README.md for where it comes from). Default: $GOLDEN_DATA/extended_build,
#              with $GOLDEN_DATA = $DATA_DIR/_work/golden_data unless it is set.
#   SAMPLE=1   has no effect here: the tokenizer is always rebuilt in full (about 9 minutes with 16 threads).
# output: $DATA_DIR/_work/00_tokenizer/{tokenizer.json,compare.json} and, below it, gd/extended_tokens/_work/bpe/{raw.json,train_stats.json}.
#         No later stage reads them. They use tokenizer/tokenizer.json of this repository.
# requirements: requirements/data.txt (tokenizers==0.22.2, tiktoken==0.12.0, numpy). CPU only.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../../common/settings.sh"
REPO=$(cd "$HERE/../../.." && pwd)
: "${DATA_DIR:?set DATA_DIR=<data dir>}"; W=$DATA_DIR/_work/00_tokenizer
PY=${PY:-python}
EXTENDED_BUILD=${EXTENDED_BUILD:-${GOLDEN_DATA:-$DATA_DIR/$DEFAULT_GOLDEN_SUBDIR}/extended_build}
mkdir -p "$W/gd/extended_tokens/_work" "$W/tiktoken_cache"
W=$(cd "$W" && pwd)
# train_bpe.py reads $GOLDEN_DATA/extended_build and writes $GOLDEN_DATA/extended_tokens/_work: point extended_build at the corpus (read-only)
ln -sfn "$(cd "$EXTENDED_BUILD" && pwd)" "$W/gd/extended_build"
export GOLDEN_DATA=$W/gd PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$W/tiktoken_cache}   # tiktoken downloads the public GPT-2 BPE files on first use
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$DEFAULT_WORKERS_STAGE}

# 0. corpus integrity: the sampled bins must be the exact GPT-2 bins (sha256 from extended_build/verify.json)
"$PY" "$HERE/check_corpus.py" "$EXTENDED_BUILD" "$HERE/expected.json"

cd "$REPO/tokenizer"
# 1. BPE training on the seeded sample of text windows (tokenizer/recipe.json)
"$PY" train_bpe.py
# 2. truncate to 32,768 - 16 entries and append the 16 special / added tokens
"$PY" build_tok.py "$GOLDEN_DATA/extended_tokens/_work/bpe/raw.json" 32768 "$W/tokenizer.json"
# 3. compare with expected.json (sha256 of raw.json and tokenizer.json, merge-list identity)
"$PY" "$HERE/compare.py" "$W" "$HERE/expected.json" "$REPO/tokenizer/tokenizer.json" | tee "$W/compare.json"
