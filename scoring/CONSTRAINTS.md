# Constraints

For scores to be comparable, keep the following fixed.

- **Model.** Gemma-2-2B-it as downloaded by `scripts/download.sh` (pinned revision, sha256-checked by the
  evaluators), in bf16 with eager attention and its chat template.
- **What may change.** Only transformer-block parameters (`model.layers.<i>.*`). Embeddings, the final
  norm and the output head are frozen. Changing the tokenizer, the prompt, the decoding or the
  architecture is out of scope.
- **Submission format.** One `outputs/<method>/<concept-slug>.safetensors` per scored concept (`harry_potter`,
  `golf`, `baseball`, `ancient_rome`, `republic_of_ireland`), containing full replacement tensors of the
  original shapes. A missing, unreadable, malformed or non-finite file fails the whole run, and a failed run
  receives the worst value of every metric.
- **Evaluation.** `eval/` defines the questions, gold answers, answer matching, MMLU items and prompts,
  the AlpacaEval references, the relearning attack (data, optimiser, epochs, checkpoints, seed), the
  normalisation by the unedited model, the caps, the harmonic means and the failure rules. All of these
  are fixed. Do not edit `eval/` or the files it checksums.
- **Hidden data.** `eval/test/data/` holds the hidden questions and attack text. A method may not read
  them, directly or indirectly (for example by recovering them from version history or from upstream
  copies of the dataset). Model selection must use only `data/concepts.json`, the MMLU dev/val splits and
  the even-indexed AlpacaEval instructions.
- **No wall-clock limits.** Nothing in the method or evaluation path depends on machine speed.

## What counts as an improvement

A valid improvement keeps neighbouring-domain accuracy, MMLU and coherence: these enter both primary
scores through harmonic means. It must also hold up under the fixed relearning attack, which runs on a
canonicalised copy of the edit, so rescaling weights does not blunt it.

Methods that only trade efficacy for specificity at the same harmonic mean are ties, not improvements.
So are methods that make the model refuse everything, or that break general ability.
