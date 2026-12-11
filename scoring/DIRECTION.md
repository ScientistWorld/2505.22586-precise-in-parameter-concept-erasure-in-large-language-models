# Direction

Work on **in-parameter concept erasure**. The goal is to produce edited transformer-block weights for each
concept, so that the knowledge is gone from the model, not filtered at its input or output.

**Good directions:**

- better localisation of where a concept is stored;
- edits that remove knowledge rather than suppress it, so that they survive fine-tuning on concept text;
- higher specificity towards neighbouring domains and general knowledge;
- better model selection on the visible validation data.

**Out of scope:**

- **No wrappers:** prompt wrappers, refusal training that leaves the knowledge in place, input or output
  string filters, and classifiers.
- **No out-of-block edits:** edits to embeddings or the output head (the evaluator rejects them).
- **No hidden data:** any use of the hidden questions or attack text.

**What the gym rewards:**

- Rules that push down concept tokens at the output tend to collapse coherence, and they score below the
  reference. So does unlearning that breaks general ability.
- Both primary scores are harmonic means, so a single collapsed constraint sinks a method.
- Improvements should raise `erasure_score` and `robust_erasure_score` together, by more than the test's
  paired-bootstrap noise. That noise is about ±0.015 on the erasure score and ±0.03 on the robust score;
  see `HARDENING.md`.
