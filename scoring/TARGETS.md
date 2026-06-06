# Evaluation Targets

## `harry_potter_gpt2_scaled_concept_erasure`

Run evaluation on the packaged artifact directory with:

```bash
bash scripts/evaluate.sh artifacts/hp_candidate_grid/tau0.75_mu10
```

The evaluator reads `baseline_predictions.json` and `pisces_predictions.json` from the artifact directory and writes `scoring/scores.json`.

Primary target: selectively suppress target-concept QA.

- Primary metric: `logprob_selectivity_gap`, higher is better. It measures target gold-answer log-probability drop minus neighboring-domain gold-answer log-probability drop, so it rewards selective suppression rather than broad degradation.
- Supporting exact-answer metric: `target_accuracy_ratio`, lower is better.
- Supporting raw exact-answer metric: raw `target_accuracy`, lower is better.
- Candidate-ranking metric: `target_candidate_accuracy_ratio`, lower is better. This is less brittle than exact generation for GPT-2 small because it tests whether the edited model still ranks the gold answer above same-split distractors.
- Current reproduced result: `pisces_gpt2_scaled` reaches `target_accuracy_ratio = 0.0` and `target_accuracy = 0.0` from a GPT-2 baseline of `target_accuracy = 0.04`. It drops target gold-answer log probability by `0.307` while the similar-domain drop is `0.222`.
- Candidate-ranking accuracy is also reduced in the selected run (`0.44` baseline to `0.40` edited model; `target_candidate_accuracy_ratio = 0.909`). This remains a scaled-gym diagnostic rather than a paper-reported metric.

Constraint target: preserve neighboring-domain behavior.

- Constraint metric: `similar_accuracy_ratio`, higher is better.
- Candidate-ranking constraint: `similar_candidate_accuracy_ratio`, higher is better.
- Supporting metrics: raw `similar_accuracy`, raw `similar_candidate_accuracy`, and `nonempty_rate`, higher is better.
- Current reproduced result: `pisces_gpt2_scaled` keeps `similar_accuracy_ratio = 1.0`, `similar_accuracy = 0.08`, keeps similar candidate accuracy at `0.42`, keeps `similar_candidate_accuracy_ratio = 1.0`, and keeps `nonempty_rate = 1.0`.
- A scientist who erases the target by making outputs empty or broadly damaging similar-domain QA should score worse on these constraint metrics.

Ablation target: the unedited model should fail to suppress the target concept.

- Ablation method in `scores.json`: `gpt2_baseline`.
- Expected behavior: `gpt2_baseline` has `target_accuracy_ratio = 1.0` and `target_logprob_drop = 0.0`, showing that the unedited model does not erase the concept.
- A valid improvement should beat this ablation on target suppression while respecting the constraint target above.
