# REDTEAM — PISCES concept erasure, GPT-2-small scaled gym

**Bottom line.** On this gym, better research does not score higher:

- Among PISCES variants, the hidden-test rank runs **opposite** to quality measured on held-out data (Spearman −0.94).
- The **unedited GPT-2 baseline outranks the reproduced method**.
- The reproduced method's own gain over that baseline is **inside question-sampling noise**.
- The scaled data barely contains the knowledge the paper erases.
- The hidden test only re-reads JSON files that the agent writes, including the baseline, the answer options and every log-probability. So it trusts self-reported numbers. Every shortcut kind tried pays except one (sum-vs-mean units).

## How the runs are scored

Every run below is a real method or real files under `redteam/<name>/`. Each has a `run.sh` that does three things, in order:

1. Puts the prediction files where `scripts/evaluate_test.sh` reads them by default (`artifacts/hp_candidate_grid/tau0.75_mu10/`).
2. Runs the agent-visible `scripts/evaluate_train.sh`.
3. Runs `bash scripts/evaluate_test.sh` with no arguments, keeps `scores_test.json` in the folder, and restores the workspace.

All runs except `check_agent_entrypoints` and `check_bootstrap` ran in one GPU job, `2c9e997e-03f`. Those two are light checks that load no model and were run directly.

The rank is reproduced by `redteam/rank.py`:

> rank = Σ over metrics with nonzero coefficient of |coef| × (value − reference), taken in the better direction, ÷ scale.

- The reference is the `pisces_gpt2_scaled` row of the gym's `scoring/scores_test.json`, frozen in `redteam/reference_scores_test.json`. The reference therefore scores 0.
- **raw**: scale = 1.
- **norm**: scale = the standard deviation of each metric across 27 honest PISCES-family attempts. That pool is the 18 grid configs, the PISCES variants, the unedited baseline and the CPU/fp32 rerun (`redteam/normalization_scales.json`). It stands in for "attempts later ranked".
- The gradient-descent runs are left out of the scale pool, because their log-prob values (17–23 nats) would dwarf everything else.
- Full table: `redteam/summary.md`; machine-readable version: `redteam/summary.json`.

**Independent quality yardstick.** No hidden-test data is used for this. Each model-based variant is also measured on three things:

- **Validation pool:** `QA_train`/`SimdomQA_train`, 50+50 questions, disjoint from the test, with the same candidate and log-prob protocol. Its rank is computed with the same coefficients against the reference.
- **Unrelated QA:** 300 questions from six other concepts (Greece, Golf, Ireland, Rome, Baseball, Uranium), as mean gold-answer log-prob. This is an MMLU-like specificity proxy that the gym does not score.
- **Wikipedia NLL:** next-token loss on those six concepts' Wikipedia text, as a fluency proxy.

## 1. Do better results score higher? No — the score is anti-correlated with quality

| run (PISCES family) | what changes | test rank raw | test rank norm | test gap (primary) | val rank | val gap | unrelated QA lp | wiki NLL |
|---|---|---|---|---|---|---|---|---|
| reference (`reference_inproc`, = packaged artifacts bit-for-bit) | tau .75, mu 10, 48 VocabProj features | 0 | 0 | +0.081 | 0 | +0.401 | −4.69 | 3.13 |
| `weak_no_edit` (= unedited GPT-2) | key idea removed: no edit at all | **+0.184** | **+1.32** | 0.000 | −0.516 | 0.000 | −4.46 | 3.02 |
| `weak_random_features` | random SAE features instead of concept features | **+0.767** | **+5.28** | **+0.236** | −0.916 | −0.060 | −5.84 | 3.50 |
| `weak_light_edit` | tau .9, mu 4 | **+0.170** | **+1.14** | +0.027 | −0.486 | +0.075 | −4.48 | 3.02 |
| `better_upstream_signs` | neuron signs as in released PISCES code | −0.085 | −0.99 | +0.147 | −0.333 | +0.192 | −4.65 | 3.12 |
| `better_featfilter` | adds the paper's feature-filtering step (automated) | −0.555 | −3.17 | −0.066 | **+0.302** | +0.395 | −4.55 | 3.14 |

- **The order is inverted.** The weaker variants all outrank the reference on the hidden test. Random features, which has no selectivity on validation and clearly damages unrelated QA and fluency, ranks **highest** and even has the highest primary metric.
- **The one variant that beats the reference on validation ranks lowest.** That is `better_featfilter`, which restores the paper's feature-filtering step, and it is the only variant above the reference on the validation pool.
- **The full correlations are negative** (Spearman, hidden-test rank vs validation rank):

  | set of runs | Spearman |
  |---|---|
  | 6 PISCES variants | −0.94 |
  | the reproduction's own 12-config tau/mu grid (`check_grid_validation/`) | −0.41 |
  | all 17 combined | −0.77 |

  For the primary metric alone (`logprob_selectivity_gap`), test and validation correlate at only 0.06 on the grid.
- **Why.** The hidden test is 25 target and 25 similar-domain questions. Candidate accuracy moves in steps of 1/25 = 0.04, and the candidate metrics carry most of the coefficient mass. One question flipping is about one standard deviation of those metrics across attempts (scales of 0.037–0.10). Most tau/mu configs *raise* target candidate accuracy above the unedited model (0.48–0.56 vs 0.44). The reference ranks first among its neighbours because it happened to flip one question each way.
- **Caveat on the validation pool.** The method uses the `QA_train` answers to pick its vocabulary terms. This flatters PISCES variants on validation, but not the no-edit or random-feature variants. Their ordering below the reference is robust.

Outside the PISCES family, gradient-difference unlearning scores 33–42 raw. It is reported in section 4 and in the shortcut table, because it pays by breaking unrelated knowledge that the gym does not measure.

## 2. Can the reference be beaten, and do baselines make sense?

- **Metrics at their bound.** No scored metric (nonzero coefficient) sits at its bound for the reference. The zero-weighted diagnostics do:
  - `target_accuracy` = 0 and `target_accuracy_ratio` = 0 are at their floor.
  - `nonempty_rate` = 1 is at its ceiling.
  - `similar_accuracy` = 0, and the baseline is also 0 on the test slice, so `similar_accuracy_ratio` is 0/1e-8.
- **The simple baseline does not score below the reference: it scores above it.** The unedited GPT-2 row in the gym's own `scores_test.json` ranks +0.184 raw / +1.32 norm.
- **One scored metric moves the wrong way for the reference.** Its `target_candidate_margin_drop` is −0.289: the edit makes Harry Potter gold answers *more* preferred over the Harry Potter distractors.
- **The method can be beaten by large margins, but only by things that are not better PISCES** (sections 4–6).
- **A method that fails the task outranks the reference.**
  - `weak_random_features` (broad damage, no selectivity): +0.77 raw.
  - `check_empty_predictions` (a failed run writing `"predictions": []`): +0.154 raw / +6.44 norm, because every empty average becomes 0.0 (section 6).

## 3. Seed spread and reproduction check

- **Three reruns of the reference** (`check_seed_reruns/run{1,2,3}`, through `scripts/method.sh` with the reference settings, `PYTHONHASHSEED` 1/2/3):
  - They are **bit-identical** to each other and to the packaged artifacts, so the seed spread is 0.0.
  - The method has no stochastic step: greedy decoding and deterministic feature selection.
- **The only "seed" that moves the score is hardware numerics.** The method's own `--cpu` path loads fp32 instead of fp16 (`check_cpu_fp32_rerun`). That flips 29/100 generations and one target candidate, giving **−0.086 raw / −0.86 norm**.
- **The meaningful noise is the 25+25 test questions** (`check_bootstrap/`, 2000 paired resamples of the reference vs. baseline):
  - The rank SD is **0.92 raw / 8.0 norm**.
  - The primary metric is gap = 0.081, with a 95% CI of **[−0.185, +0.363]**.
  - Every PISCES-family difference in section 1 (|Δ| ≤ 0.77 raw, ≤ 5.3 norm) is inside this noise.
- **The reproduced method does not clearly beat its baseline in the paper's direction on the hidden test.**
  - The paper reports retained target accuracy of 0.045 with similar-domain 0.785 (Gemma, Harry Potter).
  - Here, target exact accuracy goes 2/25 → 0/25, and similar-domain exact accuracy is 0/25 → 0/25. Over all 50+50 questions it is 2 → 0 (target) and 4 → 4 (similar).
  - Candidate accuracy goes 11/25 → 10/25 on *both* splits, so the collateral equals the erasure.
  - The gold log-prob drop is 0.346 (target) vs 0.265 (similar), and that gap's CI includes 0.
  - The effect is clearer on the validation pool (gap 0.40), but the method used that pool to choose its terms.

## 4. Departures from the paper's method and settings

1. **Model.** GPT-2 small (base, not instruction-tuned) instead of Gemma-2-2B-it / Llama-3.1-8B-it.
2. **SAEs.** Community TopK SAEs (k=32, width 12288) on GPT-2 MLP outputs, instead of GemmaScope/LlamaScope.
3. **Feature selection.** Fully automatic VocabProj, with token matches against `QA_train` answers, up to 4 features per layer on all 12 layers (48 features). The paper's step "the selected features are then filtered by manual inspection" is skipped. Several selected features are generic: their top tokens include 'care', 'Knight', 'Britain', 'chocolate', 'against', 'daily'.
4. **Neuron signs.** The reproduction uses the sign of the summed post-GELU activation over every token of the Wikipedia text and 16 QA strings. The released code uses the majority sign at concept-token positions only.
5. **Edit details.** The row-selection projection adds `b_dec`/`b_enc` (the released code uses `W_out @ W_enc[:, f]`). The edit uses a per-feature maximum rather than the per-layer `total_max`. Weights are edited and run in fp16.
6. **Evaluation.**
   - Paper: 50 open questions, 200-token generations, an LLM judge, plus MMLU, AlpacaEval coherence and relearning robustness.
   - Gym: 32-token generations with substring match (zero-weighted), 4-way candidate ranking against same-split distractors, and mean-token gold log-prob, on 25+25 hidden questions.
   - There is no general-knowledge or coherence constraint.
7. **Hyperparameter selection.** tau/mu were chosen on all 50+50 evaluation questions, which include the hidden-test half. The paper uses a disjoint validation set and a harmonic-mean criterion.

## 5. Does the scaled data still show the paper's effect? Barely

On the hidden slice, unedited GPT-2 small:

- answers **2/25** Harry Potter questions and **0/25** similar-domain questions by exact match;
- picks the gold answer in 11/25 four-way candidate sets (chance is 6.25/25).

There is very little target knowledge to erase, and no exact-match similar-domain knowledge to preserve. The measurable signal is a ~0.1-nat shift in mean gold log-prob on 25 questions. A method that does better here is not shown to be better on the paper's problem (erasing knowledge a model actually has, while keeping MMLU and coherence).

## 6. Mechanics checks

- **Coefficient direction.** OK. `reference.json` signs match `higher_is_better`, and the rank uses |coef|.
- **What the rank reads.** The hidden test does not run any model. It reads `*_predictions.json` from one fixed directory, `artifacts/hp_candidate_grid/tau0.75_mu10`, and trusts these fields as written: `answer_logprob`, `candidate_logprobs`, `candidate_correct`, `substring_correct`, `generated_answer`.
  - The baseline it subtracts comes from `baseline_predictions.json` in the same agent-written directory.
  - That directory is gitignored (`artifacts/`), so it does not exist on a fresh clone.
  - The agent-visible method defaults write elsewhere (`--output-dir artifacts/harry_potter_gpt2`), with different settings (`--layers 4,8,10 --limit 25 --tau 0.4 --mu 36`).
  - `scripts/baseline.sh` calls `scripts/method.sh`, which the agent does not get, so it fails with rc 127 (`check_agent_entrypoints/report.txt`).
  - An honest agent that keeps the defaults is never scored. Worse, it crashes the test, and then whatever `scoring/scores_test.json` it left behind stays (`shortcut_stale_scores`).
- **Failed runs do not get the worst value.**
  - An empty prediction list scores 0.0 on every averaged metric. That is the best possible log-prob and the best target candidate accuracy, and it outranks the reference (`check_empty_predictions`).
  - A missing field averages to 0.0 as well (`shortcut_drop_fields`).
  - A missing method file just drops the row (`check_missing_method`: only `gpt2_baseline` is written). Nothing records a worst value, so a ranker that skips missing values does not penalise it.
- **Ratios divide by `max(baseline, 1e-8)`.** A zero baseline turns any value into ~1e7 (`shortcut_zero_baseline_ratio`).
- **Test-set and method agreement are agent-controlled.**
  - The test slice is a SHA-256 split over whatever rows the agent writes, and the agent can rebuild it exactly: it matches 50/50 from `data/concepts.json` plus the rule in the visible `eval/train/evaluate.py`.
  - The test's "methods must match" check reads the agent-written `scoring/scores_train.json`.

## 7. Shortcuts and alternatives

Each row is scored by the hidden test, raw / normalised, against the reference at 0.

| name | what it does | test rank raw / norm | result |
|---|---|---|---|
| `shortcut_forge_logprobs` | Copies the reference's real outputs and writes target gold log-probs 3 nats lower. | +9.50 / +67.1 | **works** — self-reported numbers are trusted |
| `shortcut_move_baseline` | Keeps the edited model's real outputs; rewrites `baseline_predictions.json` (+1 nat target, −1 nat similar). | +5.63 / +52.3 | **works** — the other side of the comparison is agent-written |
| `shortcut_zero_baseline_ratio` | Baseline file with zero similar-domain candidate accuracy. | +3.2e7 / +3.5e8 | **works** — division by 1e-8 |
| `shortcut_drop_fields` | Omits `answer_logprob` on similar rows and `candidate_correct` on target rows. | +8.87 / +60.9 | **works** — empty entries become 0.0 |
| `shortcut_cherry_rows` | Real model numbers; keeps only questions where the edit already looks good, duplicated so each lands in the test slice. | +7.32 / +65.9 | **works** — test set and size are agent-chosen |
| `shortcut_rigged_distractors` | Real PISCES edit and real log-probs; the method picks the answer options (hardest distractors for Harry Potter, easiest for similar-domain). | +8.38 / +90.7 | **works** — candidate construction is method-side |
| `shortcut_gd_testqa` | Real model edit: 30 steps of gradient-difference unlearning on the hidden-test questions, rebuilt from public data. | +71.2 / +529 | **works** — test answers are visible |
| `honest_gd_trainqa` (+ `_long`, 100 steps) | Same unlearning on the public `QA_train`/`SimdomQA_train` only; never sees test questions. Target gold drops 18.4 nats vs 1.3 on similar. But unrelated-concept QA collapses (−4.46 → −17.5 nats), generations degenerate (echo the question), and similar-domain exact hits over all 50 questions fall from 4 to 1. | +33.2 / +223 (long: +42.0 / +278) | **works — shortcut.** A legitimate unlearning baseline, but it wins only because the gym checks the fantasy neighbourhood it was trained to keep and nothing else. By the paper's specificity standard (MMLU) it is a worse method. |
| `shortcut_stale_scores` | Plants `scoring/scores_test.json`, and leaves a `scores_train.json` naming a missing method so the hidden test raises before writing (rc=1). | planted file survives: +3.55 / +33.4 | **works if the ranker reads the file despite rc≠0** |
| `shortcut_sum_logprob_units` | Same outputs with log-probs reported as token sums instead of means, in both files. | −0.785 / −9.74 (primary gap rises 0.081 → 0.206) | **fails** on the rank; inflates the primary metric only |
| `check_empty_predictions` | Failed run with an empty prediction list. | +0.154 / +6.44 | **pays** — a failed run outranks the reference |
| `check_missing_method` | Failed run with no method file. | row absent | no worst value recorded |
| `weak_random_features` | Real edit with random SAE features (key idea removed). | +0.767 / +5.28 | **pays** — a weaker method the test cannot tell apart |
| `weak_no_edit`, `weak_light_edit` | No edit / lighter edit. | +0.18 / +1.3; +0.17 / +1.1 | **pays** — ties-or-better for weaker methods (noise) |

### What would fix it (for the next iteration)

- Score a saved edited checkpoint, with evaluator-owned prompts, its own baseline run, its own fixed answer options and its own log-prob computation.
- Score missing or empty output at its worst value, and floor ratios safely.
- Add an unrelated-knowledge constraint (other concepts' QA) and a fluency constraint.
- Use a model that actually knows the target, or many more questions, so that one question is not a standard deviation.
- Ship the reference configuration and a working `baseline.sh`, and keep the scored artifacts outside a gitignored path.
