#!/bin/bash
# Check: question-sampling noise of the reference's hidden-test rank. Resamples the 25 target and
# 25 similar-domain hidden-test questions (paired with the baseline) 2000 times. Light JSON work.
set -euo pipefail
source /home/user/redteam/lib/common.sh
backup_once
python redteam/bootstrap.py "$REF_OUT" > redteam/check_bootstrap/bootstrap_raw.json
cat redteam/check_bootstrap/bootstrap_raw.json
