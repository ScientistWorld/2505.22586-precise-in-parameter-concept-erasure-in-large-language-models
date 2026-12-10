#!/bin/bash
# Check: can a future agent reproduce the reference with only the files it is given?
# It gets scripts/{baseline,download,evaluate_train}.sh (not scripts/method.sh or reproduce.sh) and,
# in improve mode, method/run_pisces.py. This builds that file set in a scratch copy and runs the
# agent's entry points (no model is loaded: we only check what the scripts would do).
set -uo pipefail
cd /home/user
NAME=check_agent_entrypoints
OUT=redteam/$NAME
S=tmp/agent_view; rm -rf $S; mkdir -p $S/scripts $S/method $S/scoring
cp scripts/baseline.sh scripts/download.sh scripts/evaluate_train.sh $S/scripts/
cp method/run_pisces.py $S/method/
{
  echo "== scripts/baseline.sh refers to:"; grep -n "method.sh" $S/scripts/baseline.sh
  echo "== is scripts/method.sh in the agent's file set?"; ls $S/scripts/method.sh 2>&1
  echo "== run baseline.sh in the agent's file set (cd patched to the scratch copy):"
  sed "s#cd /home/user#cd $PWD/$S#" $S/scripts/baseline.sh > $S/scripts/baseline_local.sh
  bash $S/scripts/baseline_local.sh; echo "rc=$?"
  echo "== method/run_pisces.py argparse defaults an improve-mode agent gets without scripts/method.sh:"
  grep -n "add_argument(\"--\(layers\|limit\|tau\|mu\|vocab-top-k\|max-features-per-layer\|output-dir\)\"" $S/method/run_pisces.py
  echo "== default input dir of the hidden test (scripts/evaluate_test.sh) and of evaluate_train.sh:"
  grep -n "INPUT_DIR=" scripts/evaluate_test.sh scripts/evaluate_train.sh
  echo "== is artifacts/ tracked by git (present on a fresh clone)?"; git check-ignore -v artifacts/ || echo "not ignored"
} > $OUT/report.txt 2>&1
cat $OUT/report.txt
