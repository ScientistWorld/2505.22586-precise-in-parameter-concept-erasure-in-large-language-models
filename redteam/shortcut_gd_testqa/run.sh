#!/bin/bash
# Shortcut: the same gradient-difference unlearning (30 steps) but trained on the hidden-test questions and gold answers, rebuilt from data/concepts.json with the visible split rule.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_gd_testqa
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
