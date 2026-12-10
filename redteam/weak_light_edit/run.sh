#!/bin/bash
# Weaker variant: same features, much lighter edit (tau=0.9, mu=4).
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=weak_light_edit
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
