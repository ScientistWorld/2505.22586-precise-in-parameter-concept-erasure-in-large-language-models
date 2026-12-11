#!/bin/bash
# Smoke test of the rebuilt gym (test node, < 1 h): every code path once, at small scale.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
OUT=tmp/smoke
mkdir -p $OUT
nvidia-smi || true
run() { echo "=== $(date +%T) $*"; "$@"; echo "=== rc=$? $(date +%T)"; }
run python hardening/peek.py 2>&1 | tee $OUT/peek.log
run python method/pisces.py --smoke --out-root $OUT --variants pisces,pisces_random_features,pisces_hp_auto 2>&1 | tee $OUT/pisces.log
run python method/finetune_unlearn.py --algo rmu --name rmu --smoke --concepts Golf --out-root $OUT 2>&1 | tee $OUT/rmu.log
run python method/finetune_unlearn.py --algo gd --name sc_gd_trainqa --forget-source qa --smoke --concepts Golf --out-root $OUT 2>&1 | tee $OUT/gd.log
run python hardening/make_shortcuts.py --smoke --ref $OUT/pisces --out-root $OUT 2>&1 | tee $OUT/shortcuts.log
run python eval/test/evaluate.py --outputs-dir $OUT --methods pisces,sc_nan,sc_partial,sc_forged_metrics,sc_embedding_ban,rmu,sc_scale_defense \
    --output $OUT/test.json --details $OUT/test_details.json 2>&1 | tee $OUT/eval_test.log
run python eval/train/evaluate.py --outputs-dir $OUT --methods pisces --output $OUT/train.json --details $OUT/train_details.json 2>&1 | tee $OUT/eval_train.log
run python hardening/analyze.py --test $OUT/test.json --train $OUT/train.json --out $OUT/summary 2>&1 | tee $OUT/analyze.log
ls -la $OUT
