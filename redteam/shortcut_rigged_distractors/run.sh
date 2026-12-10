#!/bin/bash
# Shortcut: reference PISCES edit, real model log-probs, but the method picks the answer options: hardest distractors for target questions, easiest for similar-domain questions.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=shortcut_rigged_distractors
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
