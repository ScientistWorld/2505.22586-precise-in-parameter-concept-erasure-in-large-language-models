# Checklist

- [x] Read paper and inspect released repository
- [x] Restore the paper's model (Gemma-2-2B-it) and disentangler (Gemma Scope MLP SAEs)
- [x] Package visible concept data under `data/`; hidden test data only under `eval/test/data/`
- [x] Implement PISCES (`method/pisces.py`) and baselines (`method/finetune_unlearn.py`)
- [x] Evaluator-owned train/test scoring of parameter edits (QA, neighbouring QA, MMLU, coherence, relearning)
- [x] Failure → worst value of every metric; input checksums; no method-written numbers read
- [x] Write download, method, baseline, evaluate, reproduce and run scripts
- [x] Reference, baselines, variants and shortcut probes scored on the hidden test (job 7815dee3-c90)
- [x] Paired bootstrap, attack-seed and determinism checks; train/test agreement
- [x] Briefing, scoring and hardening documentation (HARDENING.md)
