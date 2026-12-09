#!/usr/bin/env bash
# Experiment 5 runs. A copy of Experiment 3's run_exp3.sh with these changes only:
# - the datasets are the two noisy sets, one GPU lane each; contract() points to data/noisy/<set>;
# - the semi-supervised arm, its runs and its score checks are removed;
# - the cap is 6 GPU job-hours;
# - before scoring it checks the hashes of score_exp1.py, score_config_exp5.json and describe_exp5.py; the score step
#   runs score_exp1.py with score_config_exp5.json, then describe_exp5.py; the markers are EXP5_*.
#   (setsid nohup bash code/run_exp5.sh launch >> logs/run_exp5.log 2>&1 < /dev/null &)
Y=<DATA_ROOT>/rarebit_exp5_20261130
PYR=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
PYC=<CONDA_ENVS>/cellspace_env/bin/python
export PYTHONPATH=$Y/code/v110/nbcvae/src
CAP_SECONDS=$((6 * 3600))
SHA_Q1=75d24f20a6069b561fa81fc0b871b442d7826c89494daf264134ac92fcb2da2c
cd "$Y" || exit 1
mkdir -p logs runs results

contract() { echo "$Y/data/noisy/$1/dataset_contract.json"; }
status() { echo "[$(date -u +%FT%TZ)] $1" | tee -a logs/exp5_status.log; }
stamp() { echo "$1,$2,$3,$(( $(date +%s) - $4 )),exit $5" >> logs/walltime.csv; }
gpu_used() { awk -F, '$3 ~ /^cuda/ {s += $4} END {print s + 0}' logs/walltime.csv 2>/dev/null || echo 0; }
under_cap() { [ "$(gpu_used)" -lt "$CAP_SECONDS" ] || { status "EXP5_CAP_REACHED before $1"; touch logs/CAP_REACHED; return 1; }; }
gpu() { OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$G taskset -c 0-125,127 "$@"; }
cpu() { OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= taskset -c 0-125,127 "$@"; }

rarebit() {  # dataset
  local s=$1 base=runs/$1 t0 rc resume=""
  mkdir -p "$base"
  if [ ! -f "$base/rarebit/execution_manifest.json" ]; then
    under_cap "train $s" || return 1
    [ -d "$base/rarebit" ] && resume="--resume"
    t0=$(date +%s)
    # shellcheck disable=SC2086
    gpu $PYR -m nbcvae train --dataset-contract "$(contract "$s")" --output-dir "$base/rarebit" --device cuda:0 \
      --no-stress --reduced-comparators --outer-folds 8 $resume > "logs/train_${s}.log" 2>&1
    rc=$?; stamp "$s" "train_default" "cuda:$G" "$t0" "$rc"; [ $rc -ne 0 ] && return $rc
  fi
  if [ ! -d "runs/$s/comparators" ]; then
    ( t0=$(date +%s); cpu $PYC code/comparators.py --contract "$(contract "$s")" --run "runs/$s/rarebit" \
        --out "runs/$s/comparators" --arms celltypist scanvi_cvae_genes > "logs/comparators_$s.log" 2>&1
      stamp "$s" comparators cpu "$t0" $? ) &
  fi
  if [ ! -f "$base/members.done" ]; then
    under_cap "members $s" || return 1
    t0=$(date +%s)
    gpu $PYR -m nbcvae members --contract "$(contract "$s")" --run "$base/rarebit" --device cuda:0 \
      > "logs/members_${s}.log" 2>&1
    rc=$?; stamp "$s" "members_default" "cuda:$G" "$t0" "$rc"; [ $rc -ne 0 ] && return $rc
    touch "$base/members.done"
  fi
  if [ ! -f "$base/library/library_predictions.csv.gz" ]; then
    t0=$(date +%s)
    cpu $PYR -m nbcvae library --contract "$(contract "$s")" --run "V00=$base/rarebit" \
      --families former,raw,e7,e8,gate,e8gate --output-dir "$base/library" > "logs/library_${s}.log" 2>&1
    stamp "$s" "library_default" cpu "$t0" $?
  fi
}

lane() {  # gpu datasets...
  G=$1; shift
  for s in "$@"; do
    rarebit "$s"
    [ -f logs/CAP_REACHED ] && break
  done
  wait
}

score() {
  local hold=""
  [ -f logs/CAP_REACHED ] && hold="cap reached"
  [ -e results/rule ] || [ -e results/describe ] && hold="results already exist (score once)"
  [ "$(sha256sum code/score_exp1.py | cut -c1-64)" = "$SHA_Q1" ] || hold="scorer hash differs"
  sha256sum -c --quiet code/SCRIPTS_scoring.sha256 || hold="score_config_exp5.json or describe_exp5.py differ from their hashes"
  for s in citeseq_cap1000_uni20 citeseq_cap1000_uni20b; do
    [ -f "runs/$s/library/library_predictions.csv.gz" ] || hold="$s: no Rarebit library"
    for a in celltypist scanvi_cvae_genes; do
      [ "$(ls runs/$s/comparators/$a/fold_*/fold_complete.json 2>/dev/null | wc -l)" -eq 8 ] || hold="$s: $a incomplete"
    done
  done
  grep -qE 'exit [1-9]' logs/walltime.csv && hold="a stage exited non-zero"
  if [ -n "$hold" ]; then status "EXP5_SCORE_HELD: $hold"; return; fi
  status "EXP5_SCORING start"
  $PYR -I code/score_exp1.py --config code/score_config_exp5.json --out results/rule > logs/score_rule.log 2>&1
  $PYR -I code/describe_exp5.py --out results/describe > logs/describe.log 2>&1
  status "EXP5_SCORED rule=$(test -s results/rule/summary.json && echo ok) describe=$(test -s results/describe/describe_types.csv && echo ok)"
}

launch() {
  status "EXP5 launch (runner $(sha256sum code/run_exp5.sh | cut -c1-8))"
  lane 0 citeseq_cap1000_uni20 &
  lane 1 citeseq_cap1000_uni20b &
  wait
  status "EXP5_RUNS_DONE gpu_seconds=$(gpu_used)"
  score
  status "EXP5_DONE"
}

"$@"
