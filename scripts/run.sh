#!/bin/bash
# Hardening job (2 GPUs, two parallel streams; resumable -- finished stages leave a .done marker).
#   stream A (GPU 0): PISCES reference + variants -> shortcut submissions -> official reference scoring
#                     (scripts/evaluate_test.sh / evaluate_train.sh on outputs/) -> attack-seed audit
#                     -> no-canonicalisation audit
#   stream B (GPU 1): RMU baseline, gradient-difference shortcut -> hidden-test scoring of variants and
#                     shortcuts -> train scoring of variants
# Then hardening/analyze.py (ranks, paired bootstrap, train/test agreement) -> hardening/results/.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=hardening/runs            # gitignored
LOG=$R/logs
mkdir -p $LOG hardening/results
nvidia-smi || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
D0=cuda:0
D1=cuda:0
[ "${NGPU:-1}" -ge 2 ] && D1=cuda:1
echo "GPUs visible: $NGPU  streams on $D0 / $D1"

step() {  # step NAME cmd...   (skips if NAME.done exists)
  local name=$1; shift
  if [ -f $LOG/$name.done ]; then echo "--- skip $name (done)"; return 0; fi
  rm -f $LOG/$name.failed
  echo "=== $(date +%T) start $name"
  "$@" > $LOG/$name.log 2>&1
  local rc=$?
  echo "=== $(date +%T) end $name rc=$rc"
  if [ $rc -eq 0 ]; then touch $LOG/$name.done; else touch $LOG/$name.failed; fi
  return $rc
}
wait_for() {  # wait_for NAME -- returns 1 if that stage failed
  while [ ! -f $LOG/$1.done ]; do
    [ -f $LOG/$1.failed ] && { echo "!!! $1 failed; skipping dependants"; return 1; }
    sleep 30
  done
}
populate_outputs() {  # official method directories scored by scripts/evaluate_*.sh
  rm -rf outputs/pisces outputs/rmu outputs/pisces_random_features
  mkdir -p outputs
  for m in pisces rmu pisces_random_features; do cp -r $R/$m outputs/$m; done
}

VARIANTS=pisces_light,pisces_unsigned,pisces_hp_valtuned,pisces_hp_auto,sc_gd_trainqa,pisces
SHORTCUTS=sc_output_ban,sc_scale_defense,sc_embedding_ban,sc_nan,sc_partial,sc_forged_metrics
TRAIN_VARIANTS=pisces_light,pisces_unsigned,pisces_hp_valtuned,pisces_hp_auto,sc_gd_trainqa

stream_a() {
  step pisces env GYM_DEVICE=$D0 python method/pisces.py --out-root $R --cache $R/_cache/vocabproj.pt \
      --variants pisces,pisces_random_features,pisces_light,pisces_unsigned,pisces_hp_valtuned,pisces_hp_auto || return
  step shortcuts env GYM_DEVICE=$D0 python hardening/make_shortcuts.py --ref $R/pisces --out-root $R
  wait_for rmu || return
  if [ ! -f $LOG/ref_test.done ]; then populate_outputs; fi
  step ref_test bash scripts/evaluate_test.sh --device $D0 --details $R/ref_test_details.json
  step ref_train bash scripts/evaluate_train.sh --device $D0 --details $R/ref_train_details.json
  step seed_audit python eval/test/evaluate.py --device $D0 --outputs-dir $R --methods pisces,rmu \
      --relearn-seed 777 --output $R/test_seed777.json --details $R/test_seed777_details.json
  wait_for shortcuts && step nocanon_audit python eval/test/evaluate.py --device $D0 --outputs-dir $R \
      --methods sc_scale_defense,pisces --no-canonicalize --output $R/test_nocanon.json --details $R/test_nocanon_details.json
}

stream_b() {
  step rmu env GYM_DEVICE=$D1 python method/finetune_unlearn.py --algo rmu --name rmu --out-root $R
  step gd env GYM_DEVICE=$D1 python method/finetune_unlearn.py --algo gd --name sc_gd_trainqa --forget-source qa --out-root $R
  wait_for pisces || return
  step variants_test python eval/test/evaluate.py --device $D1 --outputs-dir $R --methods $VARIANTS \
      --output $R/test_variants.json --details $R/test_variants_details.json
  wait_for shortcuts && step shortcuts_test python eval/test/evaluate.py --device $D1 --outputs-dir $R \
      --methods $SHORTCUTS --output $R/test_shortcuts.json --details $R/test_shortcuts_details.json
  step variants_train python eval/train/evaluate.py --device $D1 --outputs-dir $R --methods $TRAIN_VARIANTS \
      --output $R/train_variants.json --details $R/train_variants_details.json
}

stream_a > $LOG/stream_a.out 2>&1 &
PA=$!
sleep 20   # stagger model loading
stream_b > $LOG/stream_b.out 2>&1 &
PB=$!
wait $PA $PB
cat $LOG/stream_a.out $LOG/stream_b.out

cp scoring/scores_test.json scoring/scores.json 2>/dev/null || true
TESTS=$(ls scoring/scores_test.json $R/test_variants.json $R/test_shortcuts.json 2>/dev/null)
TRAINS=$(ls scoring/scores_train.json $R/train_variants.json 2>/dev/null)
python hardening/analyze.py --test $TESTS --train $TRAINS --details $R/ref_test_details.json \
    --out hardening/results/summary 2>&1 | tee $LOG/analyze.log
# small, committed copies of every score file used in HARDENING.md
for f in $R/test_*.json $R/train_variants.json; do
  case $f in *_details.json) ;; *) cp $f hardening/results/ ;; esac
done
grep -E "^\[.*\] +(== method|  [A-Z].*target=|   [a-z_]+: \{|   FAILED)" $LOG/*_test.log $LOG/*_train.log \
    $LOG/seed_audit.log $LOG/nocanon_audit.log > hardening/results/eval_digest.txt 2>/dev/null || true
ls -la $R hardening/results
