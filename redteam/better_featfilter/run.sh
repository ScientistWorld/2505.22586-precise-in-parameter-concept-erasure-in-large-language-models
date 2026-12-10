#!/bin/bash
# Candidate better variant: adds an automated version of the paper's feature-filtering step (paper: VocabProj candidates are filtered by manual inspection; the reproduction skips it).
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=better_featfilter
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
