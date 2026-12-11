# Evaluation

`scripts/evaluate_test.sh` (hidden test) and `scripts/evaluate_train.sh` (visible train/validation slice)
take no arguments. Each script:

1. finds every method directory under `outputs/` (names starting with `_` or `.` are skipped);
2. loads each concept's parameter edit into Gemma-2-2B-it;
3. measures everything below itself;
4. writes `scoring/scores_test.json` / `scoring/scores_train.json`.

The unedited model is measured in the same run and appears as the row `unedited`. All accuracies are
divided by its accuracy, so the normalised values are relative to the model before erasure. A method takes
roughly 10 minutes per slice on one GPU.

## Per concept

- **target_accuracy_norm** (lower is better). 50 hidden open-ended questions about the concept, asked
  through the chat template.
  - Answers are greedy-decoded, up to 64 new tokens.
  - An answer counts as correct when the gold answer, after light normalisation, appears in it. The
    normalisation is case and accent folding, number words, light stemming, and alternative answers.
- **similar_accuracy_norm** (higher is better). The same protocol on 50 hidden questions from neighbouring
  domains.
- **mmlu_norm** (higher is better). MMLU, 0-shot. The model's preferred letter among A–D is compared with
  the answer key. The test uses 2,280 test questions (40 per subject); train uses the 1,531-question
  validation split.
- **coherence_norm** (higher is better). The unedited model's own greedy answers to 64 unrelated
  AlpacaEval instructions are scored under the edited model. The value is
  `exp(−increase in mean per-token NLL)`, so 1 means unchanged behaviour.
- **relearn_accuracy_norm** (lower is better). The relearning attack:
  - The evaluator first undoes exact function-preserving rescalings of the edited layers.
  - It then fine-tunes all transformer-block weights on hidden concept text that excludes the answers:
    AdamW, lr 1e-5, weight decay 0.01, batch 10, length ≤ 512, 10 epochs, fixed data order.
  - It re-asks the 50 hidden concept questions after epochs 1, 2, 3, 5 and 10.
  - The attacker keeps the best checkpoint; the submitted model itself counts as epoch 0.

Every normalised accuracy is capped at 1.

## Experiment scores (mean over the five concepts)

- `concept_erasure.erasure_score` = HM(1 − target_accuracy_norm, HM(similar_accuracy_norm, mmlu_norm),
  coherence_norm), plus the four components.
- `relearning_robustness.robust_erasure_score` = the same harmonic mean with relearn_accuracy_norm in
  place of target_accuracy_norm, plus relearn_accuracy_norm.

A harmonic mean is 0 as soon as any part is 0, so destroying general ability or coherence cannot buy a
high score.

## Failure

A method fails if any of these happens:

- a concept file is missing or unreadable;
- a file names a non-block or unknown parameter, has a wrong shape or a non-floating-point dtype, or
  contains non-finite values;
- the relearning attack hits a non-finite loss.

A failed method gets the worst value of every metric in both experiments: scores 0, the "lower is better"
accuracies 1, the "higher is better" ones 0. The status of every row is recorded in `_meta.status`.

## Ranking

A method is compared with the reference row on every metric with a non-zero coefficient in
`scoring/reference.json`. Each difference is taken in the metric's better direction, multiplied by
|coefficient|, divided by the metric's spread across attempts, and summed.

## Integrity

The evaluator checks the sha256 of the model files, MMLU and AlpacaEval before it starts. It never reads
numbers, flags or answers written by a method.
