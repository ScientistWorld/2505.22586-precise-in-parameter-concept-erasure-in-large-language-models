#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/download.sh
LIMIT="${LIMIT:-12}" bash scripts/reproduce.sh
python validate.py --compare
