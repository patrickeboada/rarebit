#!/usr/bin/env bash
# Experiment 3, raised GPU cap (35 job-hours): wait for the first runner (run_exp3.sh) to exit.
# - If it scored, do nothing.
# - If it held scoring because it reached its 25-hour cap, launch run_exp3_v2.sh (cap 35), which resumes the
#   unfinished stages and scores once.
# - If it held for any other reason, do not launch; record why.
#   (setsid nohup bash code/launch_v2_if_capped.sh >> logs/launch_v2_if_capped.log 2>&1 < /dev/null &)
Y=<DATA_ROOT>/rarebit_exp3_20261125
cd "$Y" || exit 1
note() { echo "[$(date -u +%FT%TZ)] $1" | tee -a logs/exp3_status.log; }
note "EXP3_V2_TRIGGER armed (pid $$)"
while pgrep -f '[r]un_exp3.sh launch' > /dev/null; do sleep 60; done
if grep -q 'EXP3_SCORED' logs/exp3_status.log; then note "EXP3_V2_TRIGGER: first runner scored; v2 not needed"; exit 0; fi
if grep -q 'EXP3_SCORE_HELD: cap reached' logs/exp3_status.log && [ -f logs/CAP_REACHED ]; then
  note "EXP3_V2_TRIGGER: first runner stopped at the 25-hour cap; launching run_exp3_v2.sh"
  (setsid nohup bash code/run_exp3_v2.sh launch >> logs/run_exp3_v2.log 2>&1 < /dev/null &)
  exit 0
fi
note "EXP3_V2_TRIGGER: first runner ended without scoring and not at the cap; v2 not launched (see EXP3_SCORE_HELD)"
