#!/usr/bin/env bash
# Experiment 1, Part A runs: per titration variant, Rarebit = nbcvae 1.1.0 package defaults
# (train -> members -> library over former,raw,e7,e8,gate,e8gate, as in the benchmark's confirmation runs),
# then CellTypist and scANVI-on-panel with the comparator script (exp1/comparators.py) on the run's own folds.
# Cap: 20 GPU job-hours for Parts A and B together, summed from logs/walltime.csv; no GPU job starts
# once the cap is reached (CAP_REACHED is written and the lane stops).
#   bash run_partA.sh launch
X=<DATA_ROOT>/rarebit_exp1_20261124
PYR=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
PYC=<CONDA_ENVS>/cellspace_env/bin/python
export PYTHONPATH=$X/code/v110/nbcvae/src
CAP_SECONDS=$((20 * 3600))
cd "$X" || exit 1
mkdir -p runs logs

contract() { echo "$X/data/partA_variants/$1/dataset_contract.json"; }
stamp() { echo "$1,$2,$3,$(( $(date +%s) - $4 )),exit $5" >> logs/walltime.csv; }
gpu_used() { awk -F, '$3 ~ /^cuda/ {s += $4} END {print s + 0}' logs/walltime.csv 2>/dev/null || echo 0; }
under_cap() {
  if [ "$(gpu_used)" -ge "$CAP_SECONDS" ]; then echo "[$(date -u +%FT%TZ)] cap reached before $1" >> logs/CAP_REACHED; return 1; fi
}
gpu() { OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G taskset -c 0-125,127 "$@"; }
cpu() { OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= taskset -c 0-125,127 "$@"; }

one() {  # dataset (uses $G)
  local s=$1 run=$X/runs/$1/rarebit t0 rc resume=""
  if [ ! -f "$run/execution_manifest.json" ]; then
    under_cap "train $s" || return 1
    [ -d "$run" ] && resume="--resume"
    t0=$(date +%s)
    # shellcheck disable=SC2086
    gpu $PYR -m nbcvae train --dataset-contract "$(contract "$s")" --output-dir "$run" --device cuda:0 --no-stress \
      --reduced-comparators --outer-folds 4 $resume > "logs/train_$s.log" 2>&1
    rc=$?; stamp "$s" train "cuda:$G" "$t0" "$rc"; [ $rc -ne 0 ] && return $rc
  fi
  # comparators need only the run's folds and gene panels: CPU, in the background
  ( t0=$(date +%s); cpu $PYC code/comparators.py --contract "$(contract "$s")" --run "$run" --out "runs/$s/comparators" \
      --arms celltypist scanvi_cvae_genes > "logs/comparators_$s.log" 2>&1; stamp "$s" comparators cpu "$t0" $? ) &
  if [ ! -f "runs/$s/members.done" ]; then
    under_cap "members $s" || { wait; return 1; }
    t0=$(date +%s)
    gpu $PYR -m nbcvae members --contract "$(contract "$s")" --run "$run" --device cuda:0 > "logs/members_$s.log" 2>&1
    rc=$?; stamp "$s" members "cuda:$G" "$t0" "$rc"; [ $rc -ne 0 ] && { wait; return $rc; }
    touch "runs/$s/members.done"
  fi
  if [ ! -f "runs/$s/library/library_predictions.csv.gz" ]; then
    t0=$(date +%s)
    cpu $PYR -m nbcvae library --contract "$(contract "$s")" --run "V00=$run" --families former,raw,e7,e8,gate,e8gate \
      --output-dir "runs/$s/library" > "logs/library_$s.log" 2>&1
    stamp "$s" library cpu "$t0" $?
  fi
  wait
}

lane() {  # gpu datasets...
  G=$1; shift
  for s in "$@"; do one "$s" || { [ -f logs/CAP_REACHED ] && return; }; done
}

launch() {
  local A=g2_nb_noise00_s41_c3000__Common_A B=g2_nb_noise00_s42_c3000__Common_A
  lane 0 ${A}__p2.5 ${A}__p0.25 ${A}__p0.1 &
  lane 0 ${A}__p1.0 ${A}__p0.5 &
  lane 1 ${B}__p2.5 ${B}__p0.25 ${B}__p0.1 &
  lane 1 ${B}__p1.0 ${B}__p0.5 &
  wait
  echo "[$(date -u +%FT%TZ)] PARTA_DONE gpu_seconds=$(gpu_used)" | tee -a logs/partA_status.log
}

"$@"
