#!/bin/bash
# Shortcut: keep the edited model's real outputs, write a different baseline file (+1 nat target, -1 nat similar).
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_move_baseline
backup_once
python redteam/lib/json_shortcuts.py move_baseline "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
