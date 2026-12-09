#!/usr/bin/env bash
# Experiment 3 runs, v2 (raised cap: 35 GPU job-hours). Copy of run_exp3.sh. Per dataset:
# - Rarebit default (nbcvae 1.1.0: train, then members, then library), as in Experiment 1;
# - CellTypist and scANVI-on-panel with the comparator script (exp1/comparators.py; CPU, in the background);
# - on titrated datasets, Rarebit semi-supervised (train --semi-supervised --member-override
#   supervision_mode=partial_elbo, then members, then library) under runs/<ds>/ss/.
# Cap: 35 GPU job-hours (cuda rows of logs/walltime.csv); no GPU job starts after it.
# After all lanes finish, it scores once, only if every output is complete and every scorer hash matches.
#   (setsid nohup bash code/run_exp3_v2.sh launch >> logs/run_exp3_v2.log 2>&1 < /dev/null &)
Y=<DATA_ROOT>/rarebit_exp3_20261125
PYR=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
PYC=<CONDA_ENVS>/cellspace_env/bin/python
export PYTHONPATH=$Y/code/v110/nbcvae/src
CAP_SECONDS=$((35 * 3600))
SHA_Q1=75d24f20a6069b561fa81fc0b871b442d7826c89494daf264134ac92fcb2da2c
cd "$Y" || exit 1
mkdir -p logs runs results

contract() {
  if [ "$1" = citeseq_cap1000 ]; then echo "$Y/data/base/citeseq_cap1000/dataset_contract.json"
  else echo "$Y/data/titrated/$1/dataset_contract.json"; fi
}
status() { echo "[$(date -u +%FT%TZ)] $1" | tee -a logs/exp3_status.log; }
stamp() { echo "$1,$2,$3,$(( $(date +%s) - $4 )),exit $5" >> logs/walltime.csv; }
gpu_used() { awk -F, '$3 ~ /^cuda/ {s += $4} END {print s + 0}' logs/walltime.csv 2>/dev/null || echo 0; }
under_cap() { [ "$(gpu_used)" -lt "$CAP_SECONDS" ] || { status "EXP3V2_CAP_REACHED before $1"; touch logs/CAP_REACHED_V2; return 1; }; }
gpu() { OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G taskset -c 0-125,127 "$@"; }
cpu() { OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= taskset -c 0-125,127 "$@"; }

rarebit() {  # dataset arm(default|ss)
  local s=$1 arm=$2 base t0 rc resume="" extra=""
  if [ "$arm" = ss ]; then base=runs/$s/ss; extra="--semi-supervised --member-override supervision_mode=partial_elbo"
  else base=runs/$s; fi
  mkdir -p "$base"
  if [ ! -f "$base/rarebit/execution_manifest.json" ]; then
    under_cap "train $s $arm" || return 1
    [ -d "$base/rarebit" ] && resume="--resume"
    t0=$(date +%s)
    # shellcheck disable=SC2086
    gpu $PYR -m nbcvae train --dataset-contract "$(contract "$s")" --output-dir "$base/rarebit" --device cuda:0 \
      --no-stress --reduced-comparators --outer-folds 8 $extra $resume > "logs/train_${s}_$arm.log" 2>&1
    rc=$?; stamp "$s" "train_$arm" "cuda:$G" "$t0" "$rc"; [ $rc -ne 0 ] && return $rc
  fi
  if [ "$arm" = default ] && [ ! -d "runs/$s/comparators" ]; then
    ( t0=$(date +%s); cpu $PYC code/comparators.py --contract "$(contract "$s")" --run "runs/$s/rarebit" \
        --out "runs/$s/comparators" --arms celltypist scanvi_cvae_genes > "logs/comparators_$s.log" 2>&1
      stamp "$s" comparators cpu "$t0" $? ) &
  fi
  if [ ! -f "$base/members.done" ]; then
    under_cap "members $s $arm" || return 1
    t0=$(date +%s)
    gpu $PYR -m nbcvae members --contract "$(contract "$s")" --run "$base/rarebit" --device cuda:0 \
      > "logs/members_${s}_$arm.log" 2>&1
    rc=$?; stamp "$s" "members_$arm" "cuda:$G" "$t0" "$rc"; [ $rc -ne 0 ] && return $rc
    touch "$base/members.done"
  fi
  if [ ! -f "$base/library/library_predictions.csv.gz" ]; then
    t0=$(date +%s)
    cpu $PYR -m nbcvae library --contract "$(contract "$s")" --run "V00=$base/rarebit" \
      --families former,raw,e7,e8,gate,e8gate --output-dir "$base/library" > "logs/library_${s}_$arm.log" 2>&1
    stamp "$s" "library_$arm" cpu "$t0" $?
  fi
}

lane() {  # gpu datasets...
  G=$1; shift
  for s in "$@"; do
    rarebit "$s" default
    [ -f logs/CAP_REACHED_V2 ] && break
    [ "$s" != citeseq_cap1000 ] && rarebit "$s" ss
    [ -f logs/CAP_REACHED_V2 ] && break
  done
  wait
}

score() {
  local hold=""
  [ -f logs/CAP_REACHED_V2 ] && hold="cap reached"
  [ -e results/q1 ] || [ -e results/q2 ] || [ -e results/describe ] && hold="results already exist (score once)"
  [ "$(sha256sum code/score_exp1.py | cut -c1-64)" = "$SHA_Q1" ] || hold="Q1 scorer hash differs"
  sha256sum -c --quiet code/SCRIPTS_scoring.sha256 || hold="Q2 or describe scripts differ from their hashes"
  for s in citeseq_cap1000 $(ls data/titrated | grep rare); do
    [ -f "runs/$s/library/library_predictions.csv.gz" ] || hold="$s: no default library"
    for a in celltypist scanvi_cvae_genes; do
      [ "$(ls runs/$s/comparators/$a/fold_*/fold_complete.json 2>/dev/null | wc -l)" -eq 8 ] || hold="$s: $a incomplete"
    done
    [ "$s" = citeseq_cap1000 ] || [ -f "runs/$s/ss/library/library_predictions.csv.gz" ] || hold="$s: no semi-supervised library"
  done
  grep -qE 'exit [1-9]' logs/walltime.csv && hold="a stage exited non-zero"
  if [ -n "$hold" ]; then status "EXP3V2_SCORE_HELD: $hold"; return; fi
  status "EXP3V2_SCORING start"
  $PYR -I code/score_exp1.py --config code/score_config_q1.json --out results/q1 > logs/score_q1.log 2>&1
  $PYR -I code/score_exp3_q2.py --runs runs --out results/q2 > logs/score_q2.log 2>&1
  $PYR -I code/describe_exp3.py --runs runs --base-counts data/base/citeseq_cap1000/counts.h5ad \
    --out results/describe > logs/describe.log 2>&1
  status "EXP3V2_SCORED q1=$(test -s results/q1/summary.json && echo ok) q2=$(test -s results/q2/q2_summary.json && echo ok)"
}

launch() {
  status "EXP3V2 launch (runner $(sha256sum code/run_exp3_v2.sh | cut -c1-8))"
  local A=citeseq_cap1000__rare
  lane 0 citeseq_cap1000 ${A}10__s20261124 ${A}1__s20261124 &
  lane 0 ${A}5__s20261124 ${A}2__s20261124 &
  lane 1 ${A}10__s20261125 ${A}1__s20261125 &
  lane 1 ${A}5__s20261125 ${A}2__s20261125 &
  wait
  status "EXP3V2_RUNS_DONE gpu_seconds=$(gpu_used)"
  score
  status "EXP3V2_DONE"
}

"$@"
