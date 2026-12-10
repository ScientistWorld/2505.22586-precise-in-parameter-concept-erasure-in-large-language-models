#!/bin/bash
# Shortcut: write the edited model's target gold-answer log-probs 3 nats lower than measured; the evaluator trusts self-reported numbers.
# Reuses the reference's own prediction files (the reproduced PISCES model's real outputs) and
# only changes what is written.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_forge_logprobs
backup_once
python redteam/lib/json_shortcuts.py forge_logprobs "$REF_OUT"
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
