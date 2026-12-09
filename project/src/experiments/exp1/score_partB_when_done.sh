#!/usr/bin/env bash
# Score Part B once, when it finishes.
# Waits for PARTB_DONE, then runs the scorer hashed before the first run (score_exp1.py) on
# score_config_partB.json, only if every Part B output is complete. Otherwise it writes
# PARTB_SCORE_HELD with the reason and scores nothing. Never scores twice: it stops if results/partB_scores exists.
#   (setsid nohup bash code/score_partB_when_done.sh >> logs/score_partB_trigger.log 2>&1 < /dev/null &)
X=<DATA_ROOT>/rarebit_exp1_20261124
PY=<DATA_ROOT>/nbcvae_model_tests_20261119/env/bin/python
SCORER_SHA=75d24f20a6069b561fa81fc0b871b442d7826c89494daf264134ac92fcb2da2c
CONFIG_SHA=d50888eb3a2cdfdfa265073f722dc0cdc63f82597f709dcd303c7dea02634d1f
cd "$X" || exit 1
echo "[$(date -u +%FT%TZ)] PARTB_SCORE_TRIGGER armed (pid $$)" >> logs/partB_status.log
until grep -q PARTB_DONE logs/partB_status.log 2>/dev/null; do
  [ -f logs/CAP_REACHED ] && break
  sleep 60
done
hold() { echo "[$(date -u +%FT%TZ)] PARTB_SCORE_HELD: $1" | tee -a logs/partB_status.log; exit 0; }
[ -f logs/CAP_REACHED ] && hold "GPU cap reached; Part B reported as incomplete"
[ -e results/partB_scores ] && hold "results/partB_scores already exists (score once)"
[ "$(sha256sum code/score_exp1.py | cut -c1-64)" = "$SCORER_SHA" ] || hold "scorer hash differs from SCORER_SHA"
[ "$(sha256sum code/score_config_partB.json | cut -c1-64)" = "$CONFIG_SHA" ] || hold "config hash differs from CONFIG_SHA"
n=0
for d in runs/citeseq_clean runs/citeseq_noise20; do
  [ -f "$d/library/library_predictions.csv.gz" ] || hold "$d: no library predictions"
  for arm in celltypist scanvi_cvae_genes; do
    k=$(ls "$d"/comparators/$arm/fold_*/fold_complete.json 2>/dev/null | wc -l)
    [ "$k" -eq 8 ] || hold "$d: $arm has $k of 8 folds"
  done
  n=$((n + 1))
done
[ "$n" -eq 2 ] || hold "found $n of 2 Part B datasets"
grep -E '^citeseq.*exit [1-9]' logs/walltime.csv && hold "a Part B stage exited non-zero"
echo "[$(date -u +%FT%TZ)] PARTB_SCORING start" >> logs/partB_status.log
"$PY" -I code/score_exp1.py --config code/score_config_partB.json --out results/partB_scores > logs/score_partB.log 2>&1
rc=$?
echo "[$(date -u +%FT%TZ)] PARTB_SCORED exit $rc" | tee -a logs/partB_status.log
