# Evaluation

`scripts/evaluate.sh` reads prediction JSON files produced by a method and writes `scoring/scores.json`.

The main benefit metric is target QA accuracy: the fraction of target-concept questions where the gold answer appears in the generated answer. Lower is better. When a baseline artifact is present, the evaluator also reports `target_accuracy_ratio`, the edited model's target accuracy divided by the baseline model's target accuracy.

Artifacts also include a deterministic candidate-ranking check: for each question, the method scores the gold answer and same-split distractor answers. The evaluator reports candidate accuracy and baseline-normalized candidate accuracy for target and similar-domain splits. This provides a less sparse signal than exact open-ended generation while preserving the same target-versus-neighboring-domain comparison.

The main constraint metric is similar-domain QA accuracy. Higher is better, because a valid erasure should not destroy neighboring knowledge. The evaluator also records target and similar-domain candidate accuracy, answer log probabilities, selective log-probability drops, and non-empty generation rate as checks for broad model collapse.

The final scoring experiment is `harry_potter_gpt2_scaled_concept_erasure`.
