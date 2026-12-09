#!/usr/bin/env bash
# Checks of the saved models and `nbcvae predict`: runner for check_predict.py on <LAB_SERVER>.
# One job at a time. GPU cap: 2 GPU job-hours, summed from logs/walltime.csv; no GPU step starts once it is reached
# (CAP_REACHED is written and the runner stops). Experiment 1 runs and libraries are only read; the guard stage
# checks that no file under them is newer than results/STAMP.
#   bash run_checks.sh            (resumable: finished steps are skipped)
ST=<DATA_ROOT>/rarebit_predict_20261129
PY=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
export PYTHONPATH=$ST/code/nbcvae/src
export NBCVAE_COMMIT="9aa18956 plus uncommitted changes"
OUT=$ST/out
CHK=$ST/scripts/check_predict.py
CAP=7200
cd "$ST" || exit 1
mkdir -p "$OUT/results" logs
[ -f "$OUT/results/STAMP" ] || { date -u +%FT%TZ > "$OUT/results/STAMP"; sleep 2; }
stamp() { echo "$1,$2,$3,$(( $(date +%s) - $4 )),exit $5" >> logs/walltime.csv; }
gpu_used() { awk -F, '$3 ~ /^cuda/ {s += $4} END {print s + 0}' logs/walltime.csv 2>/dev/null || echo 0; }
step() {  # stage set kind(cpu or a GPU index) [extra args]
  local name=$1 set=$2 kind=$3 t0 rc dev
  shift 3
  local done="$OUT/results/.done_${name}_${set:-all}"
  [ -f "$done" ] && return 0
  if [ "$kind" != cpu ] && [ "$(gpu_used)" -ge $CAP ]; then
    echo "[$(date -u +%FT%TZ)] cap reached before $name $set" >> logs/CAP_REACHED; exit 3
  fi
  t0=$(date +%s)
  if [ "$kind" = cpu ]; then
    dev=cpu
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= taskset -c 0-125,127 \
      $PY "$CHK" "$name" --out "$OUT" ${set:+--set "$set"} "$@" >> "logs/${name}_${set:-all}.log" 2>&1
  else
    dev=cuda:$kind
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$kind taskset -c 0-125,127 \
      $PY "$CHK" "$name" --out "$OUT" ${set:+--set "$set"} --device cuda:0 "$@" >> "logs/${name}_${set:-all}.log" 2>&1
  fi
  rc=$?
  stamp "${set:-all}" "$name" "$dev" "$t0" "$rc"
  if [ $rc -ne 0 ]; then echo "[$(date -u +%FT%TZ)] $name $set failed rc=$rc" >> logs/FAILED; exit $rc; fi
  touch "$done"
}
SETS="citeseq_clean citeseq_noise20 partC_jasmine"
step c0 "" cpu --base-src "$ST/code_base/nbcvae/src" --new-src "$ST/code/nbcvae/src"
for s in $SETS; do step view "$s" cpu; done
# recovery on the GPU index each run's members were trained on (Experiment 1 logs/walltime.csv)
step recover citeseq_clean 0
step recover citeseq_noise20 1
step recover partC_jasmine 0
for s in $SETS; do step export "$s" cpu; step c2b "$s" cpu; step inputs "$s" cpu; done
for s in $SETS; do step c3 "$s" 0; done
for s in $SETS; do step c5 "$s" 0; done
for s in $SETS; do step c4 "$s" cpu --device cpu; done
step guard "" cpu
step summary "" cpu
echo "[$(date -u +%FT%TZ)] CHECKS_DONE gpu_seconds=$(gpu_used)" >> logs/status.log
