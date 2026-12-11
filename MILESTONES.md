# Reproduction Milestones

**Current: core_claim_plus** (rebuilt Gemma-2-2B-it gym; see HARDENING.md)

## Progress Log

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

### [2026-12-11] - core_claim_plus (hardening iteration: gym rebuilt on the paper's model)
- Rebuilt the gym on Gemma-2-2B-it with the Gemma Scope MLP SAEs (the paper's model and disentangler),
  five of the paper's concepts, and evaluator-owned scoring of submitted parameter edits. The evaluator
  runs hidden QA, MMLU, coherence and a relearning attack.
- PISCES reference (paper's Harry Potter features and settings; other concepts automatic selection plus
  validation sweep), hidden test:
  - erasure_score 0.895: target 0.144, similar 0.851, MMLU 0.969, coherence 0.942;
  - robust_erasure_score 0.731: relearned accuracy 0.466.
  - Paper Table 6 on the same concepts: target 0.071, similar 0.847, MMLU 0.992, relearned 0.588.
- RMU baseline: erasure 0.716 (target 0.412), robust 0.351 (relearned 0.837). This reproduces the paper's
  robustness claim in its direction, about 35x the attack-seed noise.
- Ablations (random features, light edit) rank below the reference beyond paired-bootstrap noise;
  train/test Spearman 0.86. See HARDENING.md.
