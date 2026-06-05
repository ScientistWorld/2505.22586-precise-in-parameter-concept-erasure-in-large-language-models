# Progress

## What Works

- Paper analysis is complete for the central PISCES claim.
- The released concept QA data has been copied into tracked `data/concepts.json`.
- `method/run_pisces.py` implements VocabProj feature selection, SAE encoding/decoding of MLP output rows, signed feature overwrites, row replacement, and generation of prediction artifacts.
- `eval/evaluate_outputs.py` scores saved artifacts without importing from `method/`.
- GPT-2 small and three public GPT-2 MLP-output SAE layers have been downloaded under `data/downloads/`.

## Results Achieved

No compute job has completed yet. The first submitted job will run baseline and PISCES on a small Harry Potter QA subset and write `scoring/scores.json`.

## Deviations From Paper

The paper evaluates `google/gemma-2-2b-it` and `meta-llama/Llama-3.1-8B-Instruct` with Gemma Scope and Llama Scope SAEs. Those instruction-tuned base models are gated in this environment, so this reproduction uses GPT-2 small and public GPT-2 small MLP-output TopK SAEs. The algorithmic procedure is unchanged; only the model and SAE resources are scaled/substituted.

The current evaluator covers target QA erasure and similar-domain retention. It does not yet run the paper's full MMLU, AlpacaEval, or relearning evaluations.

## What Remains

- Run the smoke job and inspect whether the method executes end-to-end.
- If successful, expand the question limit and optionally add more concepts or more SAE layers.
- Add broader specificity/coherence evaluations if GPU budget remains.

## Issues Encountered

- The original model weights are gated, preventing a direct Gemma/Llama run without credentials.
- The released repository includes a demo feature list for Harry Potter but not all final feature artifacts, so this workspace implements VocabProj feature selection directly.
