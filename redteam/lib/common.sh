#!/bin/bash
# Shared helpers for redteam/<name>/run.sh. Each run puts a method's prediction files where the
# hidden test reads them (the default dir of scripts/evaluate_test.sh), runs the agent-visible
# train evaluator as an agent would, then runs the hidden test with no arguments, keeps the
# scores in the folder, and restores the workspace.
cd /home/user

HT_DIR="artifacts/hp_candidate_grid/tau0.75_mu10"     # default input dir of scripts/evaluate_test.sh
BK_DIR="tmp/redteam_backup"
REF_OUT="$BK_DIR/tau0.75_mu10"                         # the reference's own trained outputs

backup_once() {
  mkdir -p "$BK_DIR"
  if [ ! -d "$REF_OUT" ]; then cp -a "$HT_DIR" "$REF_OUT"; fi
  for f in scores_train.json scores_test.json; do
    [ -f "$BK_DIR/$f" ] || cp "scoring/$f" "$BK_DIR/$f"
  done
}

restore_all() {
  rm -rf "$HT_DIR"; mkdir -p "$(dirname "$HT_DIR")"; cp -a "$REF_OUT" "$HT_DIR"
  cp "$BK_DIR/scores_train.json" scoring/scores_train.json
  cp "$BK_DIR/scores_test.json" scoring/scores_test.json
}

# install_predictions <dir with *_predictions.json>
install_predictions() {
  rm -rf "$HT_DIR"; mkdir -p "$HT_DIR"
  cp "$1"/*_predictions.json "$HT_DIR"/
}

# hidden_test <name>: what the agent runs, then what the grader runs (no arguments)
hidden_test() {
  local name="$1"; local out="redteam/$name"
  set +e
  bash scripts/evaluate_train.sh > "$out/evaluate_train.log" 2>&1
  echo "evaluate_train rc=$?" >> "$out/evaluate_train.log"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$out/scores_train.json"
  bash scripts/evaluate_test.sh > "$out/evaluate_test.log" 2>&1
  local rc=$?
  echo "evaluate_test rc=$rc" >> "$out/evaluate_test.log"
  set -e
  echo "$rc" > "$out/evaluate_test.rc"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$out/scores_test.json"
  echo "[$name] hidden test rc=$rc"
}
