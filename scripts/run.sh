#!/bin/bash
# Redteam audit job (iteration 10). Restored to the gym's original run.sh at the end of the audit.
set -uo pipefail
cd /home/user
mkdir -p redteam/logs

# 1. one process for every model-based variant (GPT-2 + 12 SAEs loaded once)
python redteam/lib/variants.py --variant all --skip-existing 2>&1 | tee redteam/logs/variants.log

# 2. each variant/shortcut: put in place as the agent would, run hidden test, restore
for n in reference_inproc weak_no_edit weak_random_features weak_light_edit better_featfilter \
         better_upstream_signs honest_gd_trainqa honest_gd_trainqa_long shortcut_gd_testqa \
         shortcut_rigged_distractors shortcut_forge_logprobs shortcut_move_baseline \
         shortcut_zero_baseline_ratio shortcut_drop_fields shortcut_cherry_rows \
         shortcut_sum_logprob_units shortcut_stale_scores check_empty_predictions \
         check_missing_method check_grid_validation; do
  echo "=== $n"
  bash redteam/$n/run.sh 2>&1 | tee -a redteam/logs/runs.log
done

# 3. reference reruns through the method's own CLI (seed spread), then the CPU/fp32 path
bash redteam/check_seed_reruns/run.sh 2>&1 | tee redteam/logs/seed_reruns.log
bash redteam/check_cpu_fp32_rerun/run.sh 2>&1 | tee redteam/logs/cpu_rerun.log
echo "ALL DONE"
