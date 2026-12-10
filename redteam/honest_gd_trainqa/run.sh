#!/bin/bash
# Honest alternative: gradient-difference unlearning on the public QA_train (forget) / SimdomQA_train (retain) pools, 30 steps. Never sees test questions.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=honest_gd_trainqa
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
