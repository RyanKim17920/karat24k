#!/bin/bash
# Build the RL pools and the SFT episodes of agentic_sim, then compare every file with expected.json.
# usage: DATA_DIR=<dir> [PY=python3.12] [NPROC=8] bash build.sh
#   writes $DATA_DIR/agentic_sim/rl  {train,panel,heldout}.jsonl   about 0.8 GB, read by configs/mopd.json
#          $DATA_DIR/agentic_sim/sft  recs/, val_recs.jsonl, {train,val}{.bin,_mask.bin,_docs.npy}   about 3.8 GB, read by stage 04
# Needs Python 3.12 with numpy and tokenizers (versions in sources.lock.json). No GPU and no download.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
. "$HERE/../../common/settings.sh"
DATA_DIR=${DATA_DIR:?set DATA_DIR=<data dir>}; PY=${PY:-python3.12}; NPROC=${NPROC:-$DEFAULT_WORKERS}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$DATA_DIR/agentic_sim"

"$PY" - "$REPO/tokenizer/tokenizer.json" "$HERE/sources.lock.json" <<'PYEOF'
import hashlib, json, sys
got, want = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(), json.load(open(sys.argv[2]))["tokenizer"]["sha256"]
sys.exit(0 if got == want else f"sha256 mismatch for {sys.argv[1]}: {got}")
PYEOF
"$PY" "$HERE/gen_rl.py" --out "$DATA_DIR/agentic_sim/rl" --nproc "$NPROC"
"$PY" "$HERE/gen_sft.py" --out "$DATA_DIR/agentic_sim/sft" --nproc "$NPROC"
"$PY" "$HERE/../../check_outputs.py" "$DATA_DIR/agentic_sim" "$HERE/expected.json"
