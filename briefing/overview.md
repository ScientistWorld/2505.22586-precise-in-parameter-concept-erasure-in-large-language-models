# Overview

This gym is about **concept erasure in a language model's own parameters**. A method receives an
instruction-tuned language model (Gemma-2-2B-it) and the name of a concept, and it must change the model's
weights so that the model no longer knows the concept. At the same time, the model must keep:

- its knowledge of neighbouring topics;
- its general knowledge;
- its normal behaviour.

The erasure also has to survive an attacker who fine-tunes the edited model on text about the concept.

Five concepts are scored: Harry Potter, Golf, Baseball, Ancient Rome and Republic of Ireland. A method
submits one edited set of transformer-block weights per concept. The evaluator does everything else
itself: it loads each edit, asks hidden questions, measures general knowledge and coherence, runs the
relearning attack, and computes every score.

The reference implementation reproduces the paper's method, *PISCES* (Gur-Arieh et al., 2025), with the
paper's model and disentangler; see `briefing/method.md`. It is compared with RMU, the paper's main
fine-tuning baseline. It reproduces the paper's claim in the paper's direction:

- comparable or better erasure with good specificity;
- much lower recovery under relearning (normalised relearned accuracy 0.47 vs 0.84 for RMU).

Entry points:

| script | what it does |
|---|---|
| `scripts/download.sh` | fetch the model, the SAEs, MMLU and AlpacaEval |
| `scripts/method.sh` / `scripts/baseline.sh` | build the edits into `outputs/` |
| `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh` | score every method under `outputs/` |
| `scripts/run.sh` | end-to-end reproduction of the stored scores |
