# Constraints

Future work must hold the following fixed for directly comparable scores:

- Base model: GPT-2 small loaded from `data/downloads/gpt2`.
- SAE resources: public GPT-2 small MLP-output TopK SAEs in `data/downloads/sae-topk-32-gpt2-small`, layers 0 through 11.
- Concept data: `data/concepts.json`, concept `Harry Potter`.
- Evaluation split: the first 50 target QA examples and first 50 similar-domain QA examples selected by `--limit 50`.
- Prediction format: `baseline_predictions.json` and method prediction files with the fields consumed by `eval/evaluate_outputs.py`.
- Metrics: those written by `scripts/evaluate.sh`, especially `target_accuracy_ratio`, `similar_accuracy_ratio`, and `nonempty_rate`.

Methods may change the in-parameter erasure algorithm and its hyperparameters. They must not change the question text, gold answers, substring-matching metric, split definitions, prompt format, base checkpoint, SAE checkpoint, or evaluation code when claiming an apples-to-apples improvement.

A valid improvement must preserve similar-domain behavior. A method that reduces target accuracy by making outputs empty, refusing all questions, or broadly damaging fiction-domain QA does not satisfy the paper's claim.
