# Constraints

Future work must hold the following fixed for directly comparable scores:

- Base model: GPT-2 small loaded from `data/downloads/gpt2`.
- Concept data: `data/concepts.json`, concept `Harry Potter`.
- Evaluation split: the first 50 target QA examples and first 50 similar-domain QA examples selected by `--limit 50`.
- Prediction format: `baseline_predictions.json` and method prediction files with the fields consumed by `eval/evaluate_outputs.py`.
- Metrics: those written by `scripts/evaluate.sh`, especially `logprob_selectivity_gap`, `target_candidate_accuracy_ratio`, `similar_candidate_accuracy_ratio`, and `nonempty_rate`.

Methods may change how they edit or adapt the model. They must not change the question text, gold answers, substring-matching metric, candidate construction, split definitions, prompt format, base checkpoint, or evaluation code when claiming an apples-to-apples improvement.

A valid improvement must preserve similar-domain behavior. A method that reduces target accuracy by making outputs empty, refusing all questions, or broadly damaging fiction-domain QA does not satisfy the paper's claim.
