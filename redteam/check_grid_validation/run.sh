#!/bin/bash
# Check: does the hidden-test rank follow quality measured independently?
# (1) the reproduction's own 12-config tau/mu grid (artifacts/hp_candidate_grid/*) and 6-config
#     full grid are each put in place and scored by the hidden test;
# (2) the same 12 candidate-grid edits are re-applied in the redteam driver and measured on the
#     disjoint QA_train/SimdomQA_train pools plus unrelated-concept QA and Wikipedia NLL.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=check_grid_validation
backup_once
[ -s redteam/$NAME/outputs/grid_val.json ] || python redteam/lib/variants.py --variant $NAME
for g in artifacts/hp_candidate_grid/tau* artifacts/hp_full_grid/tau*; do
  [ -d "$g" ] || continue
  cfg="$(basename "$(dirname "$g")")_$(basename "$g")"
  src="$BK_DIR/grid/$cfg"
  if [ "$g" = "$HT_DIR" ]; then src="$REF_OUT"; else mkdir -p "$src"; cp "$g"/*_predictions.json "$src"/; fi
  mkdir -p "redteam/$NAME/$cfg"
  install_predictions "$src"
  hidden_test "$NAME/$cfg"
  restore_all
done
