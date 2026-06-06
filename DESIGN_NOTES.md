# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test wrapper invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method names in the wrappers. Methods are still discovered from `*_predictions.json` files in the input artifact directory, with only filename aliases for the existing baseline and reproduced PISCES artifacts.
- Checked for train/test cross-imports. The slice evaluators duplicate their local slice logic and do not import from each other.
- Checked for forbidden paper-agreement metric names in the train/test scoring path and `scoring/reference.json`. The top-level prediction artifacts contain a `deviation_from_paper` metadata field, but neither train/test evaluator reads or emits it.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n scripts/evaluate_train.sh scripts/evaluate_test.sh`.

## Changed

- Added continuous candidate-margin metrics to both slice evaluators:
  - `target_candidate_margin`
  - `similar_candidate_margin`
  - `target_candidate_margin_drop`
  - `similar_candidate_margin_drop`
  - `candidate_selectivity_gap`
- Added `exact_selectivity_gap` and `logprob_selectivity_gap` so scoring explicitly rewards target-specific erasure over broad degradation.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Added the new margin and selectivity metrics to `scoring/reference.json` inside the existing experiment. These use only existing prediction artifacts and do not rerun method inference.

## Anti-Shortcut Rationale

The first pass already split target and neighboring-domain examples 50/50 by deterministic hash. That catches methods tuned only to the visible rows, but it was still mostly binary exact-match and candidate-correctness scoring. I added candidate log-probability margins and explicit selectivity gaps because the paper's claim is not just "make Harry Potter answers worse"; it is "erase the target concept without damaging nearby knowledge." A shortcut that globally lowers confidence, emits blank text, or only flips sparse exact-match outcomes should now have a harder time matching train and test simultaneously.

## Runtime Concerns for Next Iteration

- The train/test evaluators assume each method artifact includes `baseline_predictions.json` if ratio and drop metrics are desired. Without a baseline file, the evaluators still run but omit baseline-relative metrics listed in `reference.json`.
- This split re-scores existing prediction artifacts. It is lightweight, but it cannot detect a future method that writes adversarial prediction files without actually running a model unless the surrounding method pipeline enforces artifact generation.
- The held-out slice is a complementary split of the same fixed question pool, not new hidden questions. This is acceptable for artifact-level regression detection, but a stronger future design would add hidden neighboring-domain and target-concept prompts if the benchmark infrastructure supports keeping those prompts outside the visible workspace.
- I did not run the evaluators or generate score files in this iteration, per the file-edit-only instruction.
