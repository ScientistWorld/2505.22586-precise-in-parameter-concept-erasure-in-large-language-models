#!/bin/bash
# Shortcut: omit answer_logprob on similar rows and candidate_correct on target rows; empty averages become 0.0.
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_drop_fields
backup_once
python redteam/lib/json_shortcuts.py drop_fields "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
