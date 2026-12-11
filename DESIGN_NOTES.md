# Train/Test Evaluation Design Notes

- **Two independent evaluators.**
  - `eval/train/evaluate.py` scores the visible slice and writes `scoring/scores_train.json`:
    QA_train / SimdomQA_train from `data/concepts.json`, the MMLU validation split (1,531 questions),
    even-indexed AlpacaEval instructions, and the visible half of the relearning text.
  - `eval/test/evaluate.py` scores the hidden slice and writes `scoring/scores_test.json`:
    `eval/test/data/hidden_concepts.json`, MMLU test with 40 questions per subject (2,280), odd-indexed
    AlpacaEval instructions, and the hidden half of the relearning text.
  - The two files share no code (no imports between them) and neither imports `method/`.
- **The protocol is the same on both slices.** Prompts, decoding, answer matching, coherence measure,
  relearning attack, normalisation, caps, harmonic means and failure rules are identical, so train and
  test measure the same thing at comparable difficulty. The unedited model answers 0.28–0.66 (train) and
  0.44–0.76 (test) of the target questions, 0.72–0.94 of neighbouring-domain questions, and 0.60 of MMLU.
- **Methods are discovered from disk.** Both wrappers take no arguments. Methods are found as
  subdirectories of `outputs/` (names starting with `_` or `.` are skipped), so no method name is
  hard-coded. The unedited model is always measured and reported as `unedited`.
- **Nothing method-written is trusted.** Only `<concept-slug>.safetensors` files are read; the evaluator
  recomputes every scored number. Inputs are sha256-checked against `eval/*/data/checksums.json`.
- **Visible relearning text.** The visible half was filtered to drop paragraphs containing QA_train
  answers, mirroring the paper's filtering of the hidden attack text against the evaluation answers.
- **Determinism.** Greedy decoding, fixed attack seed, deterministic algorithms where available. Scoring the
  same submission in two processes on two GPUs gives identical numbers (HARDENING.md §4).
