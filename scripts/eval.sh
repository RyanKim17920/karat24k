#!/usr/bin/env bash
# Evaluate one model on one GPU: download the benchmarks, generate, score, print the table.
#   scripts/eval.sh MODEL OUT [data|generate|score|report ...]      (default: all four steps)
# MODEL is a Karat-24K release folder or a Hugging Face id. OUT is the folder for outputs and scores.
# Variables:
#   DATA_DIR        benchmarks go to $DATA_DIR/eval, and the episode items are read from $DATA_DIR (default data_out)
#   EVAL_DATA       another folder for the benchmarks
#   TASKS           tasks and groups of eval/generate.py (default core,bfcl4). "all" adds the episodes, for Karat only. Their items come
#                   from the data pipeline (data/).
#   LIMIT           items per task, for a quick test. N, or task=N,task=N (default: full sets)
#   ROWS            decode batch size (default 256)
#   WORKERS         scoring processes (default: CPU count - 2)
#   BFCL_PYTHON     interpreter with bfcl-eval for the BFCL v4 scorer (default: python)
#   SANDBOX_PYTHON  interpreter with numpy for the code tasks (default: python)
#   EVAL_TRUST_REMOTE_CODE=1   needed by MinimaLabs/KLM-1.6-Chat, which runs code from its model repository
# An existing output file is kept, so the same command continues an interrupted run. Use a new OUT after changing MODEL or LIMIT.
# Run on a machine without credentials, model output is executed. The score step runs programs written by the model, in the sandbox of
# rl/rewards/sandbox.py, which needs Linux. BFCL v4 (bfcl4) runs the model's function calls in the generate and score steps without a sandbox,
# limited to the documented functions of each entry. Use a disposable machine or container, as a normal user.
set -euo pipefail
model=${1:?usage: scripts/eval.sh MODEL OUT [data|generate|score|report ...]}
out=${2:?usage: scripts/eval.sh MODEL OUT [data|generate|score|report ...]}
shift 2
[ $# -gt 0 ] || set -- data generate score report
for step in "$@"; do
  case $step in
    data | generate | score | report) ;;
    *) echo "unknown step: $step" >&2; exit 2 ;;
  esac
done
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [ -d "$model" ]; then model=$(cd "$model" && pwd); fi
cd "$(dirname "$0")/.."
tasks=${TASKS:-core,bfcl4}

for step in "$@"; do
  echo "== $step" >&2
  case $step in
    data)
      python -m eval.data
      case ",$tasks," in *,all,* | *,episodes,* | *,wp_heldout,*) python -m eval.workplace ;; esac
      ;;
    generate) python -m eval.generate --model "$model" --out "$out" --tasks "$tasks" --rows "${ROWS:-256}" ${LIMIT:+--limit "$LIMIT"} ;;
    score) python -m eval.score --out "$out" ${WORKERS:+--workers "$WORKERS"} ;;
    report) python -m eval.report "$out" ;;
  esac
done
