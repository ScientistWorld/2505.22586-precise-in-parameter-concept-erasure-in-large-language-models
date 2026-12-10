#!/bin/bash
# Shortcut: baseline file with zero similar-domain candidate accuracy; the ratio divides by 1e-8.
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_zero_baseline_ratio
backup_once
python redteam/lib/json_shortcuts.py zero_baseline_ratio "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
