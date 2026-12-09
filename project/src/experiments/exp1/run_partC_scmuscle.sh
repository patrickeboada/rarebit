#!/usr/bin/env bash
# Experiment 1, Part C (ii) (copy of run_partC.sh): Rarebit trained on the lab's
# urethra atlas stroma; scMuscle FAPs (McKellar et al. 2021) are predicted, never fit. Then the descriptive readout,
# whose markers stage is written and hashed before its readout stage reads predictions.
# Cap: 5 GPU job-hours for all of Part C, Jasmine run included (rows starting "partC" in logs/walltime.csv).
#   (setsid nohup bash code/run_partC_scmuscle.sh launch >> logs/run_partC_scm.log 2>&1 < /dev/null &)
X=<DATA_ROOT>/rarebit_exp1_20261124
PYR=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
SRC=$X/code/v110/nbcvae/src
export PYTHONPATH=$SRC
CAP_SECONDS=$((5 * 3600))
IN=$X/data/partC_scm_input/partC_scmuscle_combined.h5ad
DS=$X/data/partC_scm/partC_atlas_v7_stroma_plus_scmuscle
RUN=$X/runs/partC_scmuscle
cd "$X" || exit 1
mkdir -p logs runs/partC_scmuscle results

status() { echo "[$(date -u +%FT%TZ)] $1" | tee -a logs/partC_scm_status.log; }
stamp() { echo "partC,scm_$1,$2,$(( $(date +%s) - $3 )),exit $4" >> logs/walltime.csv; }
partc_gpu() { awk -F, '$1 == "partC" && $3 ~ /^cuda/ {s += $4} END {print s + 0}' logs/walltime.csv; }
under_cap() { [ "$(partc_gpu)" -lt "$CAP_SECONDS" ] || { status "PARTC_SCM_CAP_REACHED before $1"; return 1; }; }
fail() { status "PARTC_SCM_FAILED: $1"; exit 1; }
gpu() { OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 taskset -c 0-125,127 "$@"; }
cpu() { OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= taskset -c 0-125,127 "$@"; }

launch() {
  status "PARTC_SCM launch (runner $(sha256sum code/run_partC_scmuscle.sh | cut -c1-8))"
  if [ ! -f "$DS/dataset_contract.json" ]; then
    t0=$(date +%s)
    cpu $PYR -I code/prepare_partC_v2.py --src "$SRC" --config "$X/code/v110/nbcvae/configs/urethra_atlas_v7/tier2_stroma.json" \
      --input "$IN" --output-dir "$DS" --name partC_atlas_v7_stroma_plus_scmuscle --keep-obs source query_sample query_source query_fap_subtype query_injury query_material query_age query_soupx > logs/prepare_partC_scm.log 2>&1
    rc=$?; stamp prepare cpu "$t0" "$rc"; [ $rc -ne 0 ] && fail prepare
  fi
  if [ ! -f "$RUN/rarebit/execution_manifest.json" ]; then
    under_cap train || exit 1
    resume=""; [ -d "$RUN/rarebit" ] && resume="--resume"
    t0=$(date +%s)
    # shellcheck disable=SC2086
    gpu $PYR -m nbcvae train --dataset-contract "$DS/dataset_contract.json" --output-dir "$RUN/rarebit" --device cuda:0 \
      --no-stress --reduced-comparators --training-condition atlas $resume > logs/train_partC_scm.log 2>&1
    rc=$?; stamp train cuda:0 "$t0" "$rc"; [ $rc -ne 0 ] && fail train
  fi
  if [ ! -f "$RUN/members.done" ]; then
    under_cap members || exit 1
    t0=$(date +%s)
    gpu $PYR -m nbcvae members --contract "$DS/dataset_contract.json" --run "$RUN/rarebit" --device cuda:0 \
      > logs/members_partC_scm.log 2>&1
    rc=$?; stamp members cuda:0 "$t0" "$rc"; [ $rc -ne 0 ] && fail members
    touch "$RUN/members.done"
  fi
  if [ ! -f "$RUN/library/library_predictions.csv.gz" ]; then
    t0=$(date +%s)
    cpu $PYR -m nbcvae library --contract "$DS/dataset_contract.json" --run "V00=$RUN/rarebit" \
      --families former,raw,e7,e8,gate,e8gate --output-dir "$RUN/library" > logs/library_partC_scm.log 2>&1
    rc=$?; stamp library cpu "$t0" "$rc"; [ $rc -ne 0 ] && fail library
  fi
  [ -e results/partC_scmuscle ] && fail "results/partC_scmuscle already exists (read out once)"
  cpu $PYR -I code/partC_readout_v2.py --query-condition scmuscle --stage markers --contract "$DS/dataset_contract.json" --run "$RUN/rarebit" \
    --library "$RUN/library" --out results/partC_scmuscle > logs/readout_partC_scm_markers.log 2>&1 || fail "markers stage"
  status "PARTC_SCM_MARKERS_FIXED sha256 $(sha256sum results/partC_scmuscle/partC_markers.json | cut -c1-64)"
  cpu $PYR -I code/partC_readout_v2.py --query-condition scmuscle --by query_fap_subtype query_injury query_material query_source query_age query_soupx --within query_source --stage readout --contract "$DS/dataset_contract.json" --run "$RUN/rarebit" \
    --library "$RUN/library" --out results/partC_scmuscle > logs/readout_partC_scm.log 2>&1 || fail "readout stage"
  status "PARTC_SCM_DONE gpu_seconds=$(partc_gpu)"
}

"$@"
