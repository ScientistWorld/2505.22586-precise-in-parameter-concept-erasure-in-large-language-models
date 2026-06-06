# Reproduction Milestones

**Current: core_claim**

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
