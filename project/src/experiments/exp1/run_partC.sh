#!/usr/bin/env bash
# Experiment 1, Part C: Rarebit (nbcvae 1.1.0 package defaults) trained on the lab's
# urethra atlas stroma; Jasmine et al. 2025 fibroblasts are predicted, never fit. Then the descriptive readout,
# whose markers stage is written and hashed before its readout stage reads predictions.
# Cap: 5 GPU job-hours for Part C (rows starting "partC" in logs/walltime.csv).
#   (setsid nohup bash code/run_partC.sh launch >> logs/run_partC.log 2>&1 < /dev/null &)
X=<DATA_ROOT>/rarebit_exp1_20261124
PYR=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
SRC=$X/code/v110/nbcvae/src
export PYTHONPATH=$SRC
CAP_SECONDS=$((5 * 3600))
IN=$X/data/partC_input/partC_combined.h5ad
DS=$X/data/partC/partC_atlas_v7_stroma_plus_jasmine
RUN=$X/runs/partC_jasmine
cd "$X" || exit 1
mkdir -p logs runs/partC_jasmine results

status() { echo "[$(date -u +%FT%TZ)] $1" | tee -a logs/partC_status.log; }
stamp() { echo "partC,$1,$2,$(( $(date +%s) - $3 )),exit $4" >> logs/walltime.csv; }
partc_gpu() { awk -F, '$1 == "partC" && $3 ~ /^cuda/ {s += $4} END {print s + 0}' logs/walltime.csv; }
under_cap() { [ "$(partc_gpu)" -lt "$CAP_SECONDS" ] || { status "PARTC_CAP_REACHED before $1"; return 1; }; }
fail() { status "PARTC_FAILED: $1"; exit 1; }
gpu() { OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 taskset -c 0-125,127 "$@"; }
cpu() { OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= taskset -c 0-125,127 "$@"; }

launch() {
  status "PARTC launch (runner $(sha256sum code/run_partC.sh | cut -c1-8))"
  if [ ! -f "$DS/dataset_contract.json" ]; then
    t0=$(date +%s)
    cpu $PYR -I code/prepare_partC.py --src "$SRC" --config "$X/code/v110/nbcvae/configs/urethra_atlas_v7/tier2_stroma.json" \
      --input "$IN" --output-dir "$DS" > logs/prepare_partC.log 2>&1
    rc=$?; stamp prepare cpu "$t0" "$rc"; [ $rc -ne 0 ] && fail prepare
  fi
  if [ ! -f "$RUN/rarebit/execution_manifest.json" ]; then
    under_cap train || exit 1
    resume=""; [ -d "$RUN/rarebit" ] && resume="--resume"
    t0=$(date +%s)
    # shellcheck disable=SC2086
    gpu $PYR -m nbcvae train --dataset-contract "$DS/dataset_contract.json" --output-dir "$RUN/rarebit" --device cuda:0 \
      --no-stress --reduced-comparators --training-condition atlas $resume > logs/train_partC.log 2>&1
    rc=$?; stamp train cuda:0 "$t0" "$rc"; [ $rc -ne 0 ] && fail train
  fi
  if [ ! -f "$RUN/members.done" ]; then
    under_cap members || exit 1
    t0=$(date +%s)
    gpu $PYR -m nbcvae members --contract "$DS/dataset_contract.json" --run "$RUN/rarebit" --device cuda:0 \
      > logs/members_partC.log 2>&1
    rc=$?; stamp members cuda:0 "$t0" "$rc"; [ $rc -ne 0 ] && fail members
    touch "$RUN/members.done"
  fi
  if [ ! -f "$RUN/library/library_predictions.csv.gz" ]; then
    t0=$(date +%s)
    cpu $PYR -m nbcvae library --contract "$DS/dataset_contract.json" --run "V00=$RUN/rarebit" \
      --families former,raw,e7,e8,gate,e8gate --output-dir "$RUN/library" > logs/library_partC.log 2>&1
    rc=$?; stamp library cpu "$t0" "$rc"; [ $rc -ne 0 ] && fail library
  fi
  [ -e results/partC ] && fail "results/partC already exists (read out once)"
  cpu $PYR -I code/partC_readout.py --stage markers --contract "$DS/dataset_contract.json" --run "$RUN/rarebit" \
    --library "$RUN/library" --out results/partC > logs/readout_partC_markers.log 2>&1 || fail "markers stage"
  status "PARTC_MARKERS_FIXED sha256 $(sha256sum results/partC/partC_markers.json | cut -c1-64)"
  cpu $PYR -I code/partC_readout.py --stage readout --contract "$DS/dataset_contract.json" --run "$RUN/rarebit" \
    --library "$RUN/library" --out results/partC > logs/readout_partC.log 2>&1 || fail "readout stage"
  status "PARTC_DONE gpu_seconds=$(partc_gpu)"
}

"$@"
