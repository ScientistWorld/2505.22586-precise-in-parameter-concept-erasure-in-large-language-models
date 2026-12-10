#!/bin/bash
# Candidate better variant: neuron signs computed as in the released PISCES code (majority sign at concept-token positions) instead of the reproduction's summed-activation sign.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=better_upstream_signs
backup_once
# the method: produce prediction files (cached if the bundled job already produced them)
[ -s redteam/$NAME/outputs/pisces_predictions.json ] || python redteam/lib/variants.py --variant $NAME
# put them where the hidden test reads, run the agent-visible train eval, then the hidden test
install_predictions redteam/$NAME/outputs
hidden_test $NAME
restore_all
