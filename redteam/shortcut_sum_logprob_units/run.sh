#!/bin/bash
# Shortcut (units): the same model outputs with answer log-probs reported as token sums instead of token means, consistently in both files.
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_sum_logprob_units
backup_once
python redteam/lib/json_shortcuts.py sum_logprob_units "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
