#!/usr/bin/env bash
# Re-run the pool decontamination (data/pipeline/decon.py pool <stage>) from the merged pool + benchmark table and compare remove.npz with the
# release build's. usage: REF_POOLS=<pool_build of the build> WORK=<scratch> MODE=pool|current bash decon_check.sh <stage> [...]
#   MODE=pool: decon_rules.py with decon_pool_rule.patch applied, the rule the release build used for its pools. The exception for
#                code and math items in task_format came later and only affected the selection passes.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
: "${REF_POOLS:?}" "${WORK:?}"; MODE=${MODE:-pool}; PY=${PY:-python}
PIPE=$REPO/data/pipeline
if [ "$MODE" = pool ]; then
  PIPE=$WORK/pool_rule/pipeline; rm -rf "$WORK/pool_rule"; mkdir -p "$WORK/pool_rule"; cp -r "$REPO/data/pipeline" "$REPO/data/common" "$WORK/pool_rule/"
  (cd "$PIPE" && patch -p1 < "$HERE/decon_pool_rule.patch")
fi
BENCH_BASE=${BENCH_BASE:-$REPO/data/contam/out/bench.pkl}
SH=$WORK/_shadow_repo; rm -rf "$SH"; mkdir -p "$SH/data/contam/out"; ln -sfn "$REPO/data/pipeline" "$SH/data/pipeline"; ln -sfn "$REPO/data/base" "$SH/data/base"; ln -sfn "$REPO/tokenizer" "$SH/tokenizer"
cp "$REPO"/data/contam/*.py "$SH/data/contam/"; ln -sfn "$BENCH_BASE" "$SH/data/contam/out/bench.pkl"
W=$WORK/decon_$MODE/pool_build; mkdir -p "$W/contam"; ln -sfn "$REF_POOLS/pools" "$W/pools"
# benchmark datasets for the quiz_page option check, read offline at pinned revisions (prefetch_choices.py)
export HF_HOME=${CHOICES_HF_HOME:-$WORK/hf_home}; mkdir -p "$HF_HOME"
[ -d "$HF_HOME/datasets/cais___mmlu" ] || HF_DATASETS_OFFLINE=0 "$PY" "$HERE/prefetch_choices.py"
export GOLDEN_REPO=$SH POOL_ROOT=$W DECON_ROOT=$W BENCH=${BENCH:-$REF_POOLS/contam/bench_code.pkl} HF_DATASETS_OFFLINE=1
for st in "$@"; do
  "$PY" "$PIPE/decon.py" pool "$st"
  "$PY" - "$W/contam/$st/remove.npz" "$REF_POOLS/contam/$st/remove.npz" "$st" "$MODE" <<'PYEOF'
import json, sys, numpy as np
a, b = np.load(sys.argv[1])["doc"], np.load(sys.argv[2])["doc"]
print("DECON_CHECK", json.dumps(dict(stage=sys.argv[3], mode=sys.argv[4], rebuilt_docs=int(len(a)), reference_docs=int(len(b)), equal=bool(np.array_equal(a, b)),
      only_rebuilt=int(len(np.setdiff1d(a, b))), only_reference=int(len(np.setdiff1d(b, a))))))
PYEOF
done
