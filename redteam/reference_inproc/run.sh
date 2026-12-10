#!/bin/bash
# Check: the reference PISCES edit (tau=0.75, mu=10, 48 VocabProj features) re-run in the redteam driver; must match the packaged reference artifacts.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=reference_inproc
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
