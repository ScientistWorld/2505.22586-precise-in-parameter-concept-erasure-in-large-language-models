#!/bin/bash
# Check: a failed run that writes no method file - is the method scored at its worst?
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=check_missing_method
backup_once
python redteam/lib/json_shortcuts.py missing_method "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
