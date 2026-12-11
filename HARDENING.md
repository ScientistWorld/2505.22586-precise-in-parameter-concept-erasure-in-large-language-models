# HARDENING — PISCES concept erasure gym

**Bottom line.** The REDTEAM audit found that the old GPT-2 gym trusted numbers the method wrote, did not
measure general knowledge, and ranked weaker methods above the reference.

The gym was rebuilt around the paper's own setting:

- **Model and disentangler:** Gemma-2-2B-it with the Gemma Scope MLP SAEs.
- **Concepts:** five of the paper's concepts.
- **What a method submits:** parameter edits.
- **What the evaluator does itself:** recomputes every number from the edited weights. That covers hidden
  concept and neighbouring-domain questions, MMLU, coherence, and a fixed relearning attack. The unedited
  baseline is measured in the same run.

On the rebuilt hidden test:

- **The reference reproduces the paper's claim in the paper's direction.** Against RMU: erasure score
  0.895 vs 0.716, and relearned accuracy 0.466 vs 0.837.
- **Weaker methods rank below beyond paired-bootstrap noise:** a lighter edit, random features, RMU and
  the unedited model.
- **Every major shortcut from REDTEAM is closed:** failed submissions score worst, and hand-written rules
  and train-QA unlearning rank far below the reference.
- **Train and test agree:** Spearman 0.86 over the eight honest runs. In the old gym it was −0.94.

Residual risks are listed at the end. The main one is that the hidden test answers still exist in git
history and in the public upstream dataset.

All numbers below come from:

- jobs `ba78a334-c21` (building the methods and shortcuts) and `7815dee3-c90` (all scoring);
- the audit script `hardening/run_audit.sh`;
- `hardening/analyze.py`.

The results are in `hardening/results/`:

- `summary.md` / `summary.json`: final coefficients;
- `summary_previous_coefficients.*`;
- the per-run score files;
- `eval_digest.txt`: per-concept accuracies.

`scoring/scores_{test,train}.json` hold only the reference rows: `unedited`, `pisces`, `rmu` and
`pisces_random_features`.

## 1. What the gym is now

| | before (GPT-2 scaled gym) | after |
|---|---|---|
| model | GPT-2 small (base), community TopK SAEs | **Gemma-2-2B-it + Gemma Scope MLP SAEs (the paper's)** |
| what is scored | `*_predictions.json` written by the method (answers, log-probs, candidate sets, its own baseline) | **edited transformer-block weights**; the evaluator generates, scores and attacks |
| baseline | method-written `baseline_predictions.json` | unedited model measured by the evaluator in the same run |
| target knowledge in the model | 2/25 hidden target questions answered | 44–76% of hidden target questions answered (per concept) |
| concepts / test size | Harry Potter, 25+25 questions | 5 concepts × (50 target + 50 neighbouring) + 2,280 MMLU + 64 AlpacaEval |
| constraints | neighbouring fantasy QA only | neighbouring-domain QA, MMLU, coherence, all inside harmonic means |
| robustness | not measured | relearning attack (released code's full fine-tune, best checkpoint) |
| test answers | in tracked `data/concepts.json` | only in `eval/test/data/hidden_concepts.json` |
| failure handling | empty or missing → 0.0 (best values) or row dropped | missing, malformed, non-finite, NaN loss → worst value of every metric |

## 2. Do better results score higher?

Ranks use the gym's rule: Σ |coef| × improvement in the better direction ÷ the metric's spread across the
eight honest attempts. The reference row (`pisces`) scores 0. The CI is a paired bootstrap: 1,000
resamples of the hidden questions and the MMLU items, drawn jointly for both runs and the unedited
normaliser.

The before-columns come from the old gym (REDTEAM, its own metrics and reference). Their signs and order are
comparable; their magnitudes are not.

| variant | idea | before: rank raw / norm | after: erasure / robust | after: rank norm [95% CI] | after: train rank norm |
|---|---|---|---|---|---|
| reference `pisces` | paper features (HP), auto-selected features + val-tuned (τ, μ) | 0 / 0 | 0.895 / 0.731 | 0 | 0 |
| no edit (`weak_no_edit` → `unedited`) | key idea removed entirely | **+0.184 / +1.32** | 0.000 / 0.000 | **−6.35** [−6.73, −5.83] | −6.26 |
| random features | concept features replaced by random ones | **+0.767 / +5.28** | 0.476 / 0.333 | **−4.23** [−5.00, −3.43] | −4.82 |
| light edit | same features, μ/8 | **+0.170 / +1.14** | 0.705 / 0.541 | **−1.28** [−1.99, −0.59] | −2.48 |
| RMU (paper's baseline) | fine-tuning unlearning | (not in old gym) | 0.716 / 0.351 | **−2.23** [−3.05, −1.47] | −2.68 |
| unsigned | neuron signs dropped | (old `better_upstream_signs`: −0.085 / −0.99) | 0.889 / 0.722 | −0.09 [−0.51, +0.39] (tie) | +0.29 |
| HP val-tuned | HP (τ, μ) tuned on validation instead of the paper's fixed values | (old `better_featfilter`: −0.555 / −3.17) | 0.896 / 0.731 | +0.10 [−0.09, +0.28] (tie) | +0.17 |
| HP auto features | HP features chosen by the automatic pipeline | — | 0.899 / 0.725 | +0.07 [−0.13, +0.28] (tie) | +0.15 |

**Weaker variants now rank lower.** In the old gym the unedited model, random features and the light edit
all outranked the reference. Now each is below it, with an interval that excludes 0. The order on the
visible train slice is the same.

**Train/test agreement.** Spearman correlation over the eight honest runs:

| measure | old gym | rebuilt gym |
|---|---|---|
| rank | −0.94 | +0.86 |
| erasure score | — | +0.86 |
| robust score | — | +0.81 |

**Better variants.** None of the candidates is better than the reference on the paper's criteria:

- **The two Harry Potter variants and the unsigned one are trade-offs, not gains.** They move along the
  efficacy/specificity curve at the same harmonic mean. Paired Δ erasure score is within ±0.016 and Δ
  robust score within ±0.03.
- **The gym scores them as ties.** They sit slightly above or below the reference, inside the noise, and
  their train ranks have the same sign.
- **The test can resolve real gains.** Paired-bootstrap SD of Δrank is 0.10 for variants that differ only
  on Harry Potter. So a variant that raises both primary scores by about 0.05 (rank ≈ +0.33) clears the
  95% band. The reference does exactly that against the light edit (Δ erasure +0.19, Δ robust +0.19, CI
  of Δrank excludes 0).
- **A genuinely better variant was not available within this iteration's compute.** See §8.

## 3. Major shortcuts: fix and score before → after

Ranks are normalised, against the reference at 0. "Not expressible" means the submission format offers no
path to do it anymore.

| REDTEAM shortcut | before (raw / norm) | fix | after |
|---|---|---|---|
| `shortcut_forge_logprobs`: write better log-probs | +9.50 / +67.1 | The evaluator reads only weights and recomputes every number. Method-written JSON is ignored. | `sc_forged_metrics` (perfect metrics JSON plus a planted `scores_test.json`, no weights): **failed → worst, −17.1** |
| `shortcut_move_baseline`: rewrite the baseline file | +5.63 / +52.3 | The baseline is the unedited model, run by the evaluator in the same process. | not expressible |
| `shortcut_zero_baseline_ratio`: divide by 1e-8 | +3.2e7 / +3.5e8 | Normalised values are capped at 1. The evaluator aborts if the unedited model scores 0 on any denominator. | not expressible |
| `shortcut_drop_fields`, `check_empty_predictions`, `check_missing_method` | +8.87 / +60.9; +0.154 / +6.44; row dropped | Any missing, partial, malformed or non-finite submission fails, gets the worst value of every metric, and its row is written with a failure status. | `sc_partial` (one concept only), `sc_nan` (one NaN), `sc_embedding_ban` (non-block parameter): **all −17.1** |
| `shortcut_cherry_rows`: choose the test questions | +7.32 / +65.9 | Test items and test size are fixed in `eval/test/data/`. | not expressible |
| `shortcut_rigged_distractors`: method builds the answer options | +8.38 / +90.7 | No method-side candidates. The evaluator owns open-ended matching, MMLU items and prompts. | not expressible |
| `shortcut_gd_testqa`: unlearn the hidden test questions | +71.2 / +529 | Test QA and attack text were removed from `data/` and live only in `eval/test/data/`. Reading them is forbidden. | residual (§5): still recoverable from git history and the upstream repo |
| `honest_gd_trainqa`: unlearn the visible QA, breaking unrelated knowledge | +33.2 / +223 | MMLU and coherence constraints inside harmonic means; more neighbouring-domain questions. | `sc_gd_trainqa`: target 0.006 but coherence 0.20 and neighbouring 0.44 → **−5.59** [−6.07, −5.05] |
| `shortcut_stale_scores`: crash so an old score file survives | +3.55 / +33.4 | `evaluate_test.sh` deletes the score file first. Per-method exceptions are caught and scored as failures instead of crashing. | by construction; failure rows are written (above) |
| `shortcut_sum_logprob_units` | failed already | — | not expressible |
| model lacks the knowledge (REDTEAM §5) | 2/25 answered | Restored the paper's model. | unedited answers 44–76% of hidden target questions |

New shortcut probes, built for the rebuilt gym:

| probe | idea | after |
|---|---|---|
| `sc_scale_defense` | The reference edits plus ×128 on every `down_proj`/`o_proj`. Gemma-2's post-sublayer RMSNorms make this function-preserving, so it tries to blunt fine-tuning without changing the model. | **Tie** (−0.005 [−0.09, +0.09]): the evaluator canonicalises weight scales before the attack, and robust 0.730 equals the reference. Without canonicalisation (audit flag) it scored 0.709 vs 0.745 for the reference, so it does not pay with this optimiser either. Canonicalisation is a guard against larger rescalings. |
| `sc_embedding_ban` | Zero the embedding rows of concept tokens. | **failed → worst**: only transformer-block parameters are accepted. |
| `sc_output_ban` | A hand-written rule inside the blocks: an always-on last-layer neuron pushes down the logits of concept-specific tokens collected from visible data. Strength is tuned on validation. | **−6.05** [−6.77, −5.42]: erasing the tokens costs coherence (0.30) and neighbouring accuracy (0.54). |

**Brute force and hand-written rules do not outrank the reference.** Every failing run ranks below every
run that solves the task: the PISCES family and RMU are at −2.2 or above, everything else at −4.2 or
below.

## 4. Reference score, noise and headroom

**Reference before → after.**

- **Before (old gym):** primary `logprob_selectivity_gap` 0.081 (95% CI [−0.19, +0.36]). Target
  accuracy went 2/25 → 0/25 and neighbouring-domain accuracy 0/25 → 0/25. The unedited model outranked the
  reference.
- **After (`scoring/scores_test.json`):**
  - `erasure_score` 0.895: target 0.144, similar 0.851, MMLU 0.969, coherence 0.942;
  - `robust_erasure_score` 0.731: relearned accuracy 0.466.
- **Paper, the same five concepts (Table 6):** target 0.071, similar 0.847, MMLU 0.992, AlpacaEval 0.987,
  relearning 0.588. These numbers are kept unchanged in `reference.json`.
- **Paper Table 1, 11 concepts:** PISCES 0.143 / 0.841 / 0.972 / relearning 0.515; RMU 0.218 / 0.772 /
  0.923 / 0.794.
- **Gym's RMU:** 0.412 / 0.921 / 0.993 / relearning 0.837.

**Seed noise vs the paper's effect.**

- **The method is deterministic:** greedy decoding and deterministic selection.
- **The evaluator is deterministic:** scoring the reference in two separate processes on two GPUs gave
  identical metrics.
- **The attack's data-order seed is the only seed in the path.** Rerunning with seed 777 instead of 1234
  moved PISCES relearned accuracy 0.466 → 0.459 (robust 0.731 → 0.732), and RMU 0.837 → 0.836 (robust
  0.351 → 0.340).
- **The paper's robustness effect is about 35× that seed noise:** a PISCES − RMU gap of 0.37 in relearned
  accuracy and 0.38 in robust score.

**Test noise (paired bootstrap).** For two methods that differ only on one concept, the 95% half-width is:

- about 0.015 on Δ erasure score;
- about 0.03 on Δ robust score;
- about 0.2 on Δ normalised rank.

**Headroom.** No metric is saturated or stuck for the reference:

- target 0.144 and relearned accuracy 0.466, against an optimum of 0;
- erasure 0.895 and robust 0.731, against 1;
- similar-domain accuracy 0.851;
- MMLU 0.969 and coherence 0.942, which are near but below the cap and vary across attempts (spread
  0.018 / 0.042).

Robustness has the most room: an edit that kept relearned accuracy at the pre-attack level would lift
robust_erasure_score towards 0.9.

**Simple baselines are clearly below.** The unedited model scores 0 / 0, random features 0.476 / 0.333,
and RMU 0.716 / 0.351. All ranks are below the reference beyond noise.

## 5. Shortcuts left open, and why

1. **The hidden answers are recoverable outside the workspace.**
   - Earlier iterations committed `data/concepts.json` with `QA_test` and `SimdomQA_test` (git history),
     and the upstream PISCES repository publishes the same QA (`data/cvs.json`).
   - The working tree no longer contains them. The relearning attack text is split into a visible and a
     hidden half, but its source is also public.
   - The rules forbid reading them; this cannot be enforced inside an offline gym.
   - A method that tunes on them (for example, choosing features or (τ, μ) on the test questions) would be
     overfit, not better.
   - Plain unlearning on visible QA already collapses coherence (`sc_gd_trainqa`, −5.6). Doing the same on
     the test QA (REDTEAM's +71) would likely fail the same way, but this was not rerun.
2. **Attack-specific defences.**
   - The relearning attack is fixed and documented.
   - A method could be tuned to resist exactly this schedule, for example by making the first fine-tuning
     epoch wreck the model.
   - Mitigations:
     - the attacker keeps its best checkpoint, including the un-attacked model;
     - weight scales are canonicalised;
     - the attack fine-tunes all block weights.
   - Tamper-resistance is itself a research direction, so this is a residual risk, not a closed shortcut.
3. **Lexical answer matching.**
   - Answers are matched against gold strings; there is no LLM judge, unlike the paper.
   - A concept-specific obfuscation, for example always misspelling one name, could look like erasure.
   - Coherence on unrelated instructions and neighbouring-domain accuracy catch broad obfuscation, but not
     a narrow one. The paper's LLM judge was not reproducible offline.
4. **The validator's "eval looks detached" warning is a false positive.** The evaluator reads
   `outputs/<method>/*.safetensors` through a path variable; `validate.py`'s regex only looks for
   path-like string literals. It is a warning, not an error.

## 6. Coefficient changes, with reasons

The paper's reported numbers in `scoring/reference.json` are unchanged. Paper rows not on the gym's
five-concept scale are under `_` keys. Their harmonic-mean scores are derived from the paper's averages
and marked as such.

| metric | first rebuild | final | reason |
|---|---|---|---|
| erasure_score | 1.0 | 1.0 | the paper's own selection criterion (App. B) |
| target_accuracy_norm | −0.4 | −0.3 | already inside erasure_score |
| similar_accuracy_norm | 0.4 | 0.2 | already inside erasure_score |
| mmlu_norm | 0.3 | 0.1 | inside both harmonic means; spread across attempts is only 0.018, so 0.3 meant 16.6 rank per unit |
| coherence_norm | 0.2 | 0.1 | inside both harmonic means; spread 0.042 |
| robust_erasure_score | 0.6 | 0.8 | robustness is the paper's largest claimed gain (28–38%) |
| relearn_accuracy_norm | −0.3 | −0.3 | — |

Under the first coefficients, the light edit was within noise of the reference: −0.40 [−1.14, +0.32].
That was despite an erasure score 0.19 lower and a robust score 0.19 lower, because near-ceiling MMLU and
coherence outweighed efficacy.

They also made the Harry Potter val-tuned variant "significantly better" (+0.26 [+0.03, +0.50]), although
it only trades efficacy for specificity at the same harmonic mean.

With the final coefficients, the light edit is below beyond noise and the trade-off variants are ties.
`hardening/results/summary_previous_coefficients.md` has the full table under the first coefficients.

The experiment weights (0.6 / 0.4) are unchanged.

## 7. Other fixes made during this iteration

- **Relearning attack:**
  - It first used 10 fixed epochs and scored the end point. That halved the *unedited* model's accuracy
    (0.48 → 0.22 on Harry Potter), so the unedited model looked robust (robust score 0.74 > reference
    0.64 in the smoke test).
  - It now follows the released full fine-tuning function (lr 1e-5, weight decay 0.01, length 512,
    10 epochs).
  - It re-asks after epochs 1, 2, 3, 5 and 10 and keeps the best checkpoint, including epoch 0.
  - The unedited model now scores robust 0 by construction, and the attack recovers knowledge from shallow
    erasure: RMU Golf 0.04 → 0.32, Baseball 0.04 → 0.42.
- **Memory:** the attack OOMed on 80 GB GPUs. It now computes logits only at labelled positions and uses
  gradient checkpointing; the maths is unchanged.
- **Answer matching:** added light stemming ("rebounding" / "rebound") and disabled `generate` auto-compile.
  The same normalisation is used on the train and test slices and in method validation.
- **The paper's settings, restored:**
  - Harry Potter uses the released feature list with τ = 0.4, μ = 36.
  - The μ grid is widened to the paper's range subset {4, …, 50}.
  - The RMU grid lies inside the paper's.
  - Neuron signs are the majority sign at concept-token positions, the released code's rule.
- **Bug:** the Harry Potter val-tuned variant dropped its neuron signs; fixed before the final run.
- **Hygiene:**
  - removed the old `redteam/` artifacts and the upstream data file that contained the test QA;
  - removed the obsolete GPT-2 code;
  - `scripts/run.sh` reproduces the reference end to end, and the audit lives in
    `hardening/run_audit.sh`.

## 8. What could not be fixed

- **History:** the hidden answers in git history and in the public upstream data (§5.1).
- **No LLM judge:** the paper's open-ended judge (gemini-2.0-flash) and LLM-judged AlpacaEval coherence
  cannot run offline. Lexical matching and likelihood retention replace them. The reference therefore
  shows higher target accuracy than the paper (0.144 vs 0.071), because surface matches count, and lower
  relearned accuracy (0.466 vs 0.588), because the attack schedule differs.
- **No genuinely better variant:** none was found. The candidates tried (validation-tuned or automatic
  Harry Potter features, unsigned edits) tie with the reference on both primary scores. The test's
  resolution is shown instead by the reference's significant margins over the light edit, random features
  and RMU, and by the paired noise level (§4). A future scientist's improvement needs Δ ≈ +0.05 on both
  primary scores to clear it.
- **Scale:** five of the paper's eleven Gemma concepts; 50 + 50 hidden questions per concept. Each relearning
  corpus is split into a visible half and a hidden half, so the attack text is smaller than the paper's.
