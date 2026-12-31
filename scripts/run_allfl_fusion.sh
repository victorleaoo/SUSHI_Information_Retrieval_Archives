#!/usr/bin/env bash
# Every equal-weight ALLFL fusion run, unattended (reports/allfl_fusion_runs.md).
#
#   nohup bash scripts/run_allfl_fusion.sh > /dev/null 2>&1 &
#   tail -f data/llm_calls_luna/logs/allfl_fusion/summary.log
#
# Steps: 1 checks, 2 parity (existing runs recomputed on seed 42 must equal the saved ones), 3 the runs,
# 4 completeness, 5 MAP@20 / MAP^u summaries. It stops at the first step that fails. Run it again to resume:
# finished (run, seed) pairs are skipped, and the parity step is skipped once it has passed for the same code.
# About 8 hours. Run nothing else on the GPU meanwhile. No LLM calls. It writes new folders in all_runs_luna_untuned/ and no existing run.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

LOGS=data/llm_calls_luna/logs/allfl_fusion
PARITY=$LOGS/parity_runs
SUMMARY=$LOGS/summary.log
MIN_FREE_GB=10
TRIES=3
mkdir -p "$LOGS"

say()  { echo "[$(date '+%F %T')] $*" | tee -a "$SUMMARY"; }
fail() { say "STOPPED: $*"; exit 1; }

exec 9> "$LOGS/lock"
flock -n 9 || fail "another copy of this script is running"

say "=== start (pid $$) ==="

# 1. checks
if [ "${CONDA_DEFAULT_ENV:-}" != sushi ]; then
    set +u  # conda's activation scripts read unset variables
    source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate sushi || fail "conda environment sushi not found"
    set -u
fi
python3 -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || fail "no GPU visible to PyTorch"
pgrep -f "[s]rc.dspy_experiments.running_experiments" > /dev/null \
    && fail "another running_experiments is active (two at once would share BM25 index folders)"
free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge "$MIN_FREE_GB" ] || fail "only ${free_gb} GB free, need $MIN_FREE_GB"
python3 -m pytest -q tests/test_allfl_fusion.py > "$LOGS/tests.log" 2>&1 || fail "unit tests failed, see $LOGS/tests.log"
say "1/5 checks passed (${free_gb} GB free)"

COMMON=(--query-types T TD --query-set hw web handbook opt_cv opt_all
        --tables PLAIN FLAUG FLEV FLEVOWN FLOPTCV FLOPTALL FDQ FDQK FDQF FDQKF FW FWEV
        --one-pass --evidence-doc-side)
OLD='-.----.-.b,-.----.-.c,-.----.-.e,W.TOFS.s---2.-,W.TOFS.s---2.c'
NEW='-.----.-.x1,-.----.-.y1,-.----.-.z1,-.----.-.n1'
NEW+=',W.TOFS.s---2.x1,W.TOFS.s---2.y1,W.TOFS.s---2.z1,W.TOFS.s---2.n1,W.TOFS.s---2.b1,W.TOFS.s---2.c1,W.TOFS.s---2.e1'

# 2. parity
code=$(cat src/dspy_experiments/running_experiments.py src/allfl_fusion.py src/hybrid_models.py src/run_generator.py \
       src/models.py | sha256sum | cut -d' ' -f1)
if [ "$(cat "$LOGS/parity_passed" 2> /dev/null)" = "$code" ]; then
    say "2/5 parity: already passed for this code, skipped"
else
    say "2/5 parity: recomputing the existing b, c, e and W runs on seed 42"
    rm -rf "$PARITY"
    python3 -u -m src.dspy_experiments.running_experiments "${COMMON[@]}" --configs="$OLD" --seeds 42 --out "$PARITY" \
        > "$LOGS/parity.log" 2>&1 || fail "the parity runs crashed, see $LOGS/parity.log"
    python3 -m src.dspy_experiments.allfl_fusion_check parity "$PARITY" >> "$SUMMARY" 2>&1 \
        || fail "recomputed runs differ from the saved ones (listed above); no new run was written"
    echo "$code" > "$LOGS/parity_passed"
    rm -rf "$PARITY"
    say "2/5 parity passed"
fi

# 3. the runs
for try in $(seq "$TRIES"); do
    say "3/5 runs, attempt $try of $TRIES: progress and ETA in $LOGS/runs.log"
    if python3 -u -m src.dspy_experiments.running_experiments "${COMMON[@]}" --configs="$NEW" >> "$LOGS/runs.log" 2>&1; then
        ok=1; break
    fi
    say "attempt $try failed: $(tail -1 "$LOGS/runs.log")"
    ok=0; sleep 60
done
[ "$ok" = 1 ] || fail "the runs failed $TRIES times, see $LOGS/runs.log (finished pairs are kept)"
say "3/5 runs finished"

# 4. completeness
python3 -m src.dspy_experiments.allfl_fusion_check complete >> "$SUMMARY" 2>&1 || fail "runs are missing (listed above)"
say "4/5 every run is complete"

# 5. summaries for the web app
(cd web_app && python3 build_seed_summaries.py --missing) > "$LOGS/summaries.log" 2>&1 \
    || fail "build_seed_summaries failed, see $LOGS/summaries.log"
python3 -m src.dspy_experiments.allfl_fusion_check complete --summaries >> "$SUMMARY" 2>&1 \
    || fail "summaries are missing (listed above)"
say "5/5 summaries written"
say "=== ALL DONE ==="
