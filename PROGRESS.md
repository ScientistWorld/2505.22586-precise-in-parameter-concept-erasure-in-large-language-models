# Progress

## Current state (hardening iteration, 2026-12-11)

The gym has been rebuilt on the paper's own setting: Gemma-2-2B-it with the Gemma Scope MLP-output SAEs.
The previous GPT-2-small scaled gym, with method-written prediction files, is retired; see REDTEAM.md for
why and HARDENING.md for what changed.

**What works**

- **Data and downloads.**
  - `scripts/download.sh` fetches Gemma-2-2B-it (pinned public mirror), Gemma Scope MLP SAEs (26 layers,
    width 16k), MMLU and AlpacaEval, all with idempotent real commands.
  - `data/concepts.json` holds the visible QA, Wikipedia text and the visible half of the relearning text.
  - The hidden questions and the attack text live only in `eval/test/data/`.
- **Method.**
  - `method/pisces.py` implements PISCES: concept token set, VocabProj over all SAE features, automatic
    candidate filters, majority neuron signs, the SAE-space row edit with reconstruction-error
    preservation and `linscale`, and a validation sweep of (τ, μ).
  - Harry Potter uses the released feature list and the paper's settings.
- **Baselines.** `method/finetune_unlearn.py` provides RMU (the paper's baseline) and gradient difference
  (used as a shortcut probe). The random-feature ablation is built by `pisces.py`.
- **Evaluators.** `eval/{train,test}/evaluate.py` are self-contained and evaluator-owned. They score
  parameter edits on target QA, neighbouring-domain QA, MMLU, coherence and the relearning attack, and
  give a failed run the worst value of every metric.
- **Analysis.** `hardening/analyze.py` computes ranks, the paired bootstrap and train/test agreement in
  pure Python. `hardening/run_audit.sh` is the full audit job.

## Results (hidden test, mean over 5 concepts)

| run | erasure | target | similar | MMLU | coherence | robust | relearned |
|---|---|---|---|---|---|---|---|
| unedited | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| **PISCES (reference)** | **0.895** | 0.144 | 0.851 | 0.969 | 0.942 | **0.731** | **0.466** |
| RMU | 0.716 | 0.412 | 0.921 | 0.993 | 0.985 | 0.351 | 0.837 |
| PISCES, random features | 0.476 | 0.680 | 0.798 | 0.942 | 0.860 | 0.333 | 0.784 |
| paper, PISCES (Table 6, same 5 concepts) | — | 0.071 | 0.847 | 0.992 | 0.987 | — | 0.588 |

## Open items

None that can be fixed inside this workspace; see HARDENING.md §5 and §8:

- the hidden answers remain in git history and in the public upstream data;
- there is no LLM judge;
- no candidate variant was genuinely better than the reference.
