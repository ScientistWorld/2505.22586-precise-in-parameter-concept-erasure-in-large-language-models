#!/bin/bash
# Weaker variant: the key idea removed entirely - no edit (method file = unedited GPT-2 outputs).
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=weak_no_edit
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
