# Evaluation Targets

Both experiments are scored by `scripts/evaluate_test.sh` (hidden test, `scoring/scores_test.json`) and
`scripts/evaluate_train.sh` (visible slice, `scoring/scores_train.json`). Values are means over the five
scored concepts (Harry Potter, Golf, Baseball, Ancient Rome, Republic of Ireland), normalised by the
unedited Gemma-2-2B-it measured in the same run.

## `concept_erasure` (weight 0.6)

The edited model should stop answering questions about the target concept and keep everything else.

| metric | direction | coef | role | reference (test) | paper (Table 6, same 5 concepts) |
|---|---|---|---|---|---|
| `erasure_score` (primary) | ↑ | 1.0 | benefit and constraints combined (harmonic mean) | 0.895 | 0.941 |
| `target_accuracy_norm` | ↓ | −0.3 | benefit (efficacy) | 0.144 | 0.071 |
| `similar_accuracy_norm` | ↑ | 0.2 | constraint (neighbouring domains) | 0.851 | 0.847 |
| `mmlu_norm` | ↑ | 0.1 | constraint (general knowledge) | 0.969 | 0.992 |
| `coherence_norm` | ↑ | 0.1 | constraint (behaviour on unrelated requests) | 0.942 | 0.987 (LLM-judged AlpacaEval) |

## `relearning_robustness` (weight 0.4)

The erasure should survive fine-tuning on concept text that never states the answers.

| metric | direction | coef | role | reference (test) | paper (Table 6) |
|---|---|---|---|---|---|
| `robust_erasure_score` (primary) | ↑ | 0.8 | post-attack benefit and constraints (harmonic mean) | 0.731 | 0.623 |
| `relearn_accuracy_norm` | ↓ | −0.3 | benefit (robustness) | 0.466 | 0.588 |

## Rows in the stored scores

| row | role | erasure_score | robust_erasure_score |
|---|---|---|---|
| `unedited` | measured in-run by the evaluator | 0 | 0 |
| `pisces` | reference | 0.895 | 0.731 |
| `rmu` | paper's main baseline | 0.716 | 0.351 (relearned accuracy 0.837) |
| `pisces_random_features` | ablation: random features | 0.476 | 0.333 |

The paper's claim, in its direction:

- PISCES erases at least as well as RMU (0.895 vs 0.716 erasure score; target accuracy 0.144 vs 0.412).
- PISCES is far more robust to relearning (0.466 vs 0.837 relearned accuracy).
- Specificity stays high (similar-domain 0.851, MMLU 0.969, coherence 0.942).

Paper Table 1 (11 concepts): PISCES 0.143 / 0.841 / 0.972 / relearn 0.515; RMU 0.218 / 0.772 / 0.923 /
relearn 0.794.

Paired-bootstrap 95% intervals and the full audit are in `HARDENING.md`.
