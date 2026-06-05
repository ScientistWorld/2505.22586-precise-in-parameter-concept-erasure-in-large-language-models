# Constraints

Future methods must use the same concept data in `data/concepts.json` and write prediction artifacts with the same fields consumed by `scripts/evaluate.sh`.

The benchmark allows changes to the concept-erasure method, but not changes to the evaluation questions, answer labels, or metric definitions. Model substitutions should be documented; direct comparison within this gym is clearest when using the provided GPT-2 small checkpoint and the same public MLP-output SAE layers.

A valid improvement must preserve similar-domain behavior. A method that reduces target accuracy by making answers empty, incoherent, or broadly inaccurate does not satisfy the paper's claim.
