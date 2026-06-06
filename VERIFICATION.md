# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a completed scaled reproduction of the concept-erasure claim. The method implementation, data packaging, scripts, train/test slices, and scoring artifacts were present, and the claimed milestone was justified.

I verified that the implementation uses the paper's actual computational pattern at reduced scale, with GPT-2 small and public GPT-2 MLP-output auxiliary resources substituted for the gated Gemma/Llama setup. The main limitation is scale and coverage: the gym does not reproduce the paper's full MMLU, AlpacaEval, relearning, or multi-concept experiments.

## Issues Found

- **Minor:** The top-level evaluator collapsed every non-baseline prediction file into the reproduced method key. That made `scripts/evaluate.sh` less reusable for future methods that emit their own `*_predictions.json` file.
- **Minor:** `scripts/evaluate.sh` defaulted to an older smoke-test artifact instead of the final packaged `tau0.75_mu10` artifact used for the recorded scores.
- **Minor:** Strictly method-agnostic documentation included unnecessary reproduced-resource and implementation wording.
- **Minor:** Two unused files, `eval/select_best.py` and `scoring/selection_metadata.json`, were method-specific leftovers and not part of the reusable gym interface.
- No critical scoring issues were found. The scored metrics are scientific quantities, not deviation-from-paper metrics, and no wall-clock speed metric is scored.

## Fixes Applied

- Updated `eval/evaluate_outputs.py` so prediction file names map to reusable method keys, while preserving the existing `baseline` and `pisces` aliases for current artifacts.
- Changed `scripts/evaluate.sh` to evaluate `artifacts/hp_candidate_grid/tau0.75_mu10` by default.
- Edited `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and `scoring/CONSTRAINTS.md` to remove unnecessary method leakage and align the documented target metrics with the scored metrics.
- Removed unused `eval/select_best.py` and `scoring/selection_metadata.json`.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh` on the final artifact.
- Smoke-tested an arbitrary prediction file name and confirmed the evaluator scores it under that method key instead of silently renaming it to the reproduced method.
- Verified all 31 URLs used by `scripts/download.sh` resolve with HTTP 200.
- Re-ran `python validate.py` and `python validate.py --compare`; both pass.

## Final Judgment

The workspace is ready as a scaled research gym. Improve-mode agents can build from the provided implementation and artifacts. From-scratch agents can use the method-agnostic problem, data, evaluation, constraints, and direction docs without needing the paper's algorithm. The scorer includes both target-concept suppression metrics and neighboring-domain retention constraints, and the evaluator reads method outputs rather than regenerating the method.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled GPT-2/public-resource benchmark rather than the paper's full gated Gemma/Llama evaluation suite.
