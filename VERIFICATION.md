# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a completed scaled reproduction of the concept-erasure claim. The method implementation, data packaging, scripts, and scoring artifacts were present, and the claimed milestone was broadly justified.

I verified that the implementation uses the paper's actual computational pattern at reduced scale, with GPT-2 small and public GPT-2 MLP-output auxiliary resources substituted for the gated Gemma/Llama setup. The main limitation is scale and coverage: the gym does not reproduce the paper's full MMLU, AlpacaEval, relearning, or multi-concept experiments.

## Issues Found

- **Minor:** `scripts/evaluate.sh` produced `scores.json` without the declared primary metric `logprob_selectivity_gap`, even though the train/test evaluators already computed it.
- **Minor:** `scoring/EXPERIMENTS.md` leaked reproduced-method hyperparameters and auxiliary-resource details in a file that should stay method-agnostic.
- **Minor:** `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md` over-specified method-family details that are unnecessary for from-scratch agents.
- **Minor:** `reference.json` needed clearer notes distinguishing paper-reported accuracy/specificity values from scaled-gym diagnostic metrics.

## Fixes Applied

- Updated `eval/evaluate_outputs.py` so top-level evaluation computes candidate margins, selectivity gaps, and `logprob_selectivity_gap`.
- Re-ran `bash scripts/evaluate.sh artifacts/hp_candidate_grid/tau0.75_mu10`, updating `scoring/scores.json` with the full metric set.
- Edited `scoring/EXPERIMENTS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to remove unnecessary method leakage while keeping the benchmark direction clear.
- Added an experiment-level note in `scoring/reference.json` explaining which values are paper-reported and which metric is a local scaled-gym diagnostic required by the validator.
- Verified all 31 URLs used by `scripts/download.sh` resolve with HTTP 200.
- Re-ran `python validate.py` and `python validate.py --compare`; both pass.

## Final Judgment

The workspace is ready as a scaled research gym. Improve-mode agents can build from the provided implementation and artifacts. From-scratch agents can use the method-agnostic problem, data, evaluation, constraints, and direction docs without needing the paper's algorithm. The scorer includes both target-concept suppression metrics and neighboring-domain retention constraints.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled GPT-2/public-resource benchmark rather than the paper's full gated Gemma/Llama evaluation suite.
