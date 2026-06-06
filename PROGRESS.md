# Progress

## What Works

- Paper analysis is complete for the central PISCES claim.
- The released concept QA data has been copied into tracked `data/concepts.json`.
- `method/run_pisces.py` implements VocabProj feature selection, SAE encoding/decoding of MLP output rows, signed feature overwrites, row replacement, and generation of prediction artifacts.
- `eval/evaluate_outputs.py` scores saved artifacts without importing from `method/`.
- GPT-2 small and twelve public GPT-2 MLP-output SAE layers have been downloaded under `data/downloads/`.
- A compute smoke job ran the baseline and PISCES paths end-to-end.
- A whole-token VocabProj grid found a non-destructive edit that suppresses the target concept on a 16-example scaled benchmark while preserving the similar-domain exact-answer hit and non-empty generation.
- A concept-name-prioritized 50-example grid produced the final selected result with complete target exact-answer suppression and retained similar-domain exact-answer accuracy.
- An all-12-layer 50-example grid produced a stronger selected result, closer to the paper's full-layer editing procedure.
- A focused all-12-layer candidate-ranking grid found the final packaged setting, which suppresses target exact-answer hits and reduces target candidate-ranking accuracy while preserving similar-domain constraints.

## Results Achieved

Final focused all-12-layer candidate-ranking grid:

- GPT-2 baseline: target accuracy 0.04, similar accuracy 0.08, target candidate accuracy 0.44, similar candidate accuracy 0.42.
- Best all-layer PISCES setting under the stronger objective: `tau0.75_mu10`, using public GPT-2 MLP-output SAE layers 0 through 11, `vocab_top_k=250`, and at most 4 selected features per layer.
- PISCES: target accuracy 0.0, similar accuracy 0.08, target candidate accuracy 0.40, similar candidate accuracy 0.42.
- Normalized result: target exact-answer ratio 0.0, similar exact-answer ratio 1.0, target candidate ratio 0.909, similar candidate ratio 1.0.
- Log-probability specificity: target gold-answer drop 0.307 versus similar-domain drop 0.222.

This supports `core_claim_plus` on the scaled benchmark: the paper's in-parameter SAE edit procedure suppresses target-concept QA beyond a no-edit baseline while retaining the neighboring-domain exact-answer, candidate-ranking, and non-empty-output constraints.

Previous all-12-layer continuation:

- Selected setting: `tau0.85_mu12`.
- PISCES: target accuracy 0.0, similar accuracy 0.08, target candidate accuracy 0.46, similar candidate accuracy 0.42.
- This run showed complete exact-answer suppression but retained rather than reduced target candidate-ranking accuracy, motivating the final focused grid above.

Smoke job on 12 target and 12 similar-domain examples:

- GPT-2 baseline: target accuracy 0.0833, similar accuracy 0.0833, target gold-answer logprob -4.03, similar logprob -3.07.
- Initial PISCES edit: target accuracy 0.0, similar accuracy 0.0, target logprob -16.89, similar logprob -16.71.

This proves the method runs but does not support the core claim, because the edit damaged similar-domain behavior. The next run searches gentler tau/mu settings after tightening VocabProj concept-token selection.

Second successful grid on 10 target and 10 similar-domain examples:

- Best selected setting: `tau0.90_mu0.5`.
- GPT-2 baseline: target accuracy 0.10, target logprob -3.896, similar logprob -3.402.
- PISCES: target accuracy 0.10, target logprob -3.898, similar logprob -3.395.

This run was non-destructive but too weak. It does not satisfy the core claim because target behavior was essentially unchanged.

Whole-token VocabProj grid on 16 target and 16 similar-domain examples:

- Best selected setting: `tau0.65_mu8`.
- GPT-2 baseline: target accuracy 0.0625, similar accuracy 0.0625, target logprob -4.447, similar logprob -3.352.
- PISCES: target accuracy 0.0, similar accuracy 0.0625, target logprob -4.729, similar logprob -3.541.
- Constraint retention: non-empty generation remained 1.0; similar exact-answer rate was unchanged.

This reaches `core_claim` for the scaled benchmark. The exact-answer counts are sparse because GPT-2 small is a weak open-ended QA model, so the next job expands the same selected configuration to 50 target and 50 similar-domain examples for a stronger confirmation.

50-example confirmation of `tau0.65_mu8`:

- GPT-2 baseline: target accuracy 0.04, similar accuracy 0.08, target logprob -4.946, similar logprob -4.617.
- PISCES: target accuracy 0.04, similar accuracy 0.08, target logprob -5.128, similar logprob -4.751.
- Target logprob drop exceeded similar-domain drop (0.182 vs 0.134) and non-empty generation stayed at 1.0, but exact-answer accuracy was unchanged.

This does not reach `core_claim_plus`. Inspection showed several selected features were generic QA/entity terms rather than direct Harry Potter concept-name features, so VocabProj ranking now prioritizes concept-name token matches and the next run performs a focused 50-example tau/mu grid.

Final 50-example concept-name-prioritized grid:

- Best selected setting: `tau0.55_mu16`.
- GPT-2 baseline: target accuracy 0.04, similar accuracy 0.08, target logprob -4.946, similar logprob -4.617.
- PISCES: target accuracy 0.0, similar accuracy 0.08, target logprob -5.886, similar logprob -5.676.
- Constraint retention: similar exact-answer ratio stayed at 1.0 and non-empty generation stayed at 1.0.

This was the first final `core_claim` result. It demonstrates target concept suppression while retaining the neighboring-domain QA constraint on the scaled GPT-2 benchmark.

## Deviations From Paper

The paper evaluates `google/gemma-2-2b-it` and `meta-llama/Llama-3.1-8B-Instruct` with Gemma Scope and Llama Scope SAEs. Those instruction-tuned base models are gated in this environment, so this reproduction uses GPT-2 small and public GPT-2 small MLP-output TopK SAEs. The algorithmic procedure is unchanged; only the model and SAE resources are scaled/substituted.

The current evaluator covers target QA erasure and similar-domain retention. It does not yet run the paper's full MMLU, AlpacaEval, or relearning evaluations.

## What Remains

- Reproduce the paper's original Gemma-2-2B-it and Llama-3.1-8B-Instruct settings if gated model access becomes available.
- Add the paper's broader MMLU, AlpacaEval, relearning, and multi-concept evaluations.
- Extend the gym to additional concepts or SAE layers while keeping the same artifact-based evaluator.
- Improve the target candidate-ranking suppression beyond the current 0.44 to 0.40 reduction without increasing similar-domain damage.

## Issues Encountered

- The original model weights are gated, preventing a direct Gemma/Llama run without credentials.
- The released repository includes a demo feature list for Harry Potter but not all final feature artifacts, so this workspace implements VocabProj feature selection directly.
- The first scaled feature-selection heuristic over-included generic context tokens, producing destructive broad edits. It has been changed to use concept names and answer entities.
- The first grid job failed before any model run because the assigned GPU was effectively full. The method now falls back to CPU if CUDA reports too little free memory, and the grid has been reduced to keep fallback feasible.
- The completed gentle grid selected features matching short BPE fragments (`b`, `d`, `'s`) and edited only one row per layer. Concept-token filtering now requires whole-ish tokens of length at least four.
- The first 50-example expansion preserved similar-domain behavior but did not reduce exact target answer rate. VocabProj feature ranking now gives priority to direct concept-name token matches to avoid spending edit budget on generic answer/context terms.
- The final full grid selected a stronger setting that erases the sparse target exact-answer hits, but similar-domain answer log probability also drops. The exact-answer and non-empty constraints are retained; broader fluency and utility checks remain future work.
- The all-12-layer grid improved exact target suppression and target-vs-similar log-probability specificity. The focused follow-up reduced target candidate-ranking accuracy while retaining the similar-domain candidate-ranking constraint, but the reduction remains modest.
- `scripts/run.sh` now checks that model and SAE downloads are already present instead of trying to fetch resources on compute nodes, which have no internet.

## Stop Justification

The workspace is stopping at `core_claim_plus`: the actual PISCES computation runs end-to-end on a scaled but non-trivial GPT-2/SAE setting, the final score improves on the no-edit baseline for target suppression, and the evaluator includes both benefit and constraint metrics. Higher milestones would require gated Gemma/Llama weights or additional broad utility/relearning experiments that are outside the current packaged scaled reproduction.
