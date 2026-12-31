#!/usr/bin/env bash
# BM25F weights for TOGS (reports/tuned_runs_plan.md, step 2). CPU only, no LLM calls. Run it again to resume.
#   conda activate sushi && bash scripts/tune_bm25f.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PARTS=${PARTS:-4}                       # parallel processes; use PARTS=2 if memory runs out
LOGS=data/tuning_gist/logs
T="python3 -m src.dspy_experiments.tuned.bm25f"
mkdir -p "$LOGS"
if [ ! -f data/tuning_gist/index_ready ]; then
    echo "building the index of all documents"
    $T build > "$LOGS/build.log" 2>&1 && touch data/tuning_gist/index_ready || { echo "FAILED, see $LOGS/build.log"; exit 1; }
fi
for stage in 1 2; do
    echo "pass $stage of 2, $PARTS processes; progress: tail -f $LOGS/stage${stage}_part0.log"
    pids=()
    for ((p = 0; p < PARTS; p++)); do
        $T run --stage $stage --part $p --parts "$PARTS" > "$LOGS/stage${stage}_part$p.log" 2>&1 & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || { echo "FAILED, see $LOGS/stage${stage}_part*.log; run again to resume"; exit 1; }; done
done
$T show
