#!/bin/bash
# Check: a failed run that writes an empty prediction list - does it get the worst value?
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=check_empty_predictions
backup_once
python redteam/lib/json_shortcuts.py empty_predictions "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
