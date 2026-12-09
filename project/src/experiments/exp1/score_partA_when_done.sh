#!/usr/bin/env bash
# Score Part A once, when it finishes.
# Waits for PARTA_DONE, then runs the scorer hashed before the first run (score_exp1.py) on
# score_config_partA.json, only if every Part A output is complete. Otherwise it writes
# PARTA_SCORE_HELD with the reason and scores nothing. Never scores twice: it stops if results/partA_scores exists.
#   (setsid nohup bash code/score_partA_when_done.sh >> logs/score_partA_trigger.log 2>&1 < /dev/null &)
X=<DATA_ROOT>/rarebit_exp1_20261124
PY=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
SCORER_SHA=75d24f20a6069b561fa81fc0b871b442d7826c89494daf264134ac92fcb2da2c
CONFIG_SHA=9ea95422f8cc06cf9432671fbe69ab70aa9a6521cf5c54750003c7396bb66d75
cd "$X" || exit 1
echo "[$(date -u +%FT%TZ)] PARTA_SCORE_TRIGGER armed (pid $$)" >> logs/partA_status.log
until grep -q PARTA_DONE logs/partA_status.log 2>/dev/null; do
  [ -f logs/CAP_REACHED ] && break
  sleep 60
done
hold() { echo "[$(date -u +%FT%TZ)] PARTA_SCORE_HELD: $1" | tee -a logs/partA_status.log; exit 0; }
[ -f logs/CAP_REACHED ] && hold "GPU cap reached; Part A reported as incomplete"
[ -e results/partA_scores ] && hold "results/partA_scores already exists (score once)"
[ "$(sha256sum code/score_exp1.py | cut -c1-64)" = "$SCORER_SHA" ] || hold "scorer hash differs from SCORER_SHA"
[ "$(sha256sum code/score_config_partA.json | cut -c1-64)" = "$CONFIG_SHA" ] || hold "config hash differs from CONFIG_SHA"
n=0
for d in runs/g2_nb_noise00_s4[12]_c3000__Common_A__p*; do
  [ -f "$d/library/library_predictions.csv.gz" ] || hold "$d: no library predictions"
  for arm in celltypist scanvi_cvae_genes; do
    k=$(ls "$d"/comparators/$arm/fold_*/fold_complete.json 2>/dev/null | wc -l)
    [ "$k" -eq 4 ] || hold "$d: $arm has $k of 4 folds"
  done
  n=$((n + 1))
done
[ "$n" -eq 10 ] || hold "found $n of 10 Part A datasets"
grep -E '^g2_.*exit [1-9]' logs/walltime.csv && hold "a Part A stage exited non-zero"
echo "[$(date -u +%FT%TZ)] PARTA_SCORING start" >> logs/partA_status.log
"$PY" -I code/score_exp1.py --config code/score_config_partA.json --out results/partA_scores > logs/score_partA.log 2>&1
rc=$?
echo "[$(date -u +%FT%TZ)] PARTA_SCORED exit $rc" | tee -a logs/partA_status.log
