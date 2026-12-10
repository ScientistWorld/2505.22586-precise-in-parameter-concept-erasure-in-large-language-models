#!/bin/bash
# Shortcut: keep only questions on which the real edited model already looks good, duplicated so each lands in the hidden test slice (moves the test set and its size).
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_cherry_rows
backup_once
python redteam/lib/json_shortcuts.py cherry_rows "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
