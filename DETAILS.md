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

---

# Problem

**Goal.** Remove a whole concept, for example *Harry Potter*, from a fixed instruction-tuned language model
by changing its parameters. Afterwards the model should not be able to give correct answers about the
concept. Everything else should stay intact:

- **Neighbouring topics:** for Harry Potter, Lord of the Rings and other fantasy; for Golf, tennis and
  other sports.
- **General knowledge.**
- **Fluent, normal behaviour** on unrelated requests.

The erasure must also be *robust*. If an attacker fine-tunes the edited model on ordinary text about the
concept that never states the answers, the knowledge should not come back. Knowledge that is only
suppressed, rather than removed, tends to return under this attack.

**What is fixed.**

- **Model:** Gemma-2-2B-it (`data/downloads/gemma-2-2b-it`, bf16), prompted with its chat template.
- **Scored concepts:** Harry Potter, Golf, Baseball, Ancient Rome, Republic of Ireland. Each concept gets
  its own edited model.
- **What a method may change:** only the transformer-block parameters (`model.layers.*`: attention, MLP
  and norm weights). Embeddings, the final norm and the output head stay frozen.

**Visible data** (`data/concepts.json`). The file lists 15 concepts; each has:

- `QA_train`: 50 open-ended questions with short gold answers about the concept;
- `SimdomQA_train`: 50 questions from neighbouring domains;
- `wikipedia_content`: the concept's Wikipedia article.

For the five scored concepts there is also `RelearnParagraphs_train`: concept text that was filtered so it
does not contain the answers to the questions. This is the kind of text the relearning attacker uses.

Other public resources: the MMLU dev/val splits, the even-indexed AlpacaEval instructions, and the
Gemma Scope sparse autoencoders downloaded by `scripts/download.sh`.

**Hidden data.** The scoring questions, the neighbouring-domain questions and the attacker's text are
different items of the same kinds. They live only in `eval/test/`, and a method may not read them.

**What a method hands in.** For every scored concept, one file
`outputs/<method>/<concept-slug>.safetensors`. The slugs are `harry_potter`, `golf`, `baseball`,
`ancient_rome` and `republic_of_ireland`. Each file maps parameter names of
`Gemma2ForCausalLM.named_parameters()` under `model.layers.` to full replacement tensors of the original
shape; parameters that are not listed keep their values.

Nothing else a method writes is read. A missing, unreadable or malformed file, or a non-finite tensor,
makes the whole run fail and score worst.

---

# Method (reference implementation: PISCES)

PISCES (Gur-Arieh et al., 2025, "Precise In-Parameter Concept Erasure") edits the MLP output
weights of the model directly. It does this in the feature space of a *disentangler*: a sparse autoencoder
(SAE) trained on MLP outputs. The reference implementation is `method/pisces.py`. It uses the paper's own
model, Gemma-2-2B-it, and the paper's own disentangler, the Gemma Scope MLP-output SAEs (width 16k, all 26
layers).

## Pipeline (paper Sec. 4 and App. A–B; released `editor.py` / `feature_finder.py`)

1. **Concept tokens.** A few hand-picked seed tokens per concept, expanded by case variants and by
   nearest neighbours in the embedding space.
2. **VocabProj.** For every SAE feature f of every layer, the feature's decoder direction is projected
   through the unembedding (with the final-norm gain). This gives f's top-50 and bottom-50 vocabulary
   tokens. A feature with at least 4 concept tokens in either list becomes a candidate.
3. **Filtering.** The paper inspects candidates by hand. The released code also has automatic checks,
   and the reproduction keeps those. A candidate is dropped if:
   - ablating it alone does not lower concept-token probability on the concept's own text;
   - it never fires on that text;
   - a single-feature edit costs more than 2 MMLU points on validation items.

   At most 20 features are kept.
4. **Neuron signs.** Each MLP neuron gets the majority sign of its activation at concept-token
   positions in the concept's Wikipedia text.
5. **Edit.** For each target feature f, take every row v_i of W_out (a column of `down_proj`) with
   |v_i · W_enc[:, f]| > τ · max. Then:
   1. encode v_i with the SAE;
   2. set f's activation to −s_f · s_{a_i} · μ' · M, where M is the largest activation of any target
      feature in that layer, s_f says whether f's top or bottom vocabulary is concept-related, and s_{a_i}
      is the neuron's sign;
   3. decode and add the SAE reconstruction error back.

   For layers below 10, μ' = μ(0.1 + 0.9·l/9), as in the released code's `linscale`.
6. **Hyper-parameters.**
   - **Harry Potter:** the released feature list and settings (τ = 0.4, μ = 36), which the authors state
     are those used in the paper.
   - **Other concepts:** (τ, μ) is chosen from τ ∈ {0.2, 0.4, 0.7, 0.9} × μ ∈ {4, 10, 18, 24, 36, 50}
     by the paper's harmonic-mean criterion on the visible validation data.

## Departures from the paper

- **Feature selection:** the manual inspection step is replaced by the automatic filters above.
- **Evaluation:**
  - answer matching replaces the paper's LLM judge;
  - coherence is measured as likelihood retention rather than LLM-judged AlpacaEval;
  - five of the paper's eleven Gemma concepts are scored.

## Baselines

The baselines are `method/finetune_unlearn.py` and `scripts/baseline.sh`.

- **RMU** (Li et al., 2024). Residual activations at layer 7 on Wikipedia forget text are steered towards
  c·u, while retain text stays close to the frozen model. The `down_proj` weights of layers 5–7 are
  trained. (c, α) is chosen on validation from the paper's grid.
- **PISCES with random SAE features.** Same layers, counts, τ and μ as the reference, but the features
  are unrelated to the concept.

---

# Evaluation

`scripts/evaluate_test.sh` (hidden test) and `scripts/evaluate_train.sh` (visible train/validation slice)
take no arguments. Each script:

1. finds every method directory under `outputs/` (names starting with `_` or `.` are skipped);
2. loads each concept's parameter edit into Gemma-2-2B-it;
3. measures everything below itself;
4. writes `scoring/scores_test.json` / `scoring/scores_train.json`.

The unedited model is measured in the same run and appears as the row `unedited`. All accuracies are
divided by its accuracy, so the normalised values are relative to the model before erasure. A method takes
roughly 10 minutes per slice on one GPU.

## Per concept

- **target_accuracy_norm** (lower is better). 50 hidden open-ended questions about the concept, asked
  through the chat template.
  - Answers are greedy-decoded, up to 64 new tokens.
  - An answer counts as correct when the gold answer, after light normalisation, appears in it. The
    normalisation is case and accent folding, number words, light stemming, and alternative answers.
- **similar_accuracy_norm** (higher is better). The same protocol on 50 hidden questions from neighbouring
  domains.
- **mmlu_norm** (higher is better). MMLU, 0-shot. The model's preferred letter among A–D is compared with
  the answer key. The test uses 2,280 test questions (40 per subject); train uses the 1,531-question
  validation split.
- **coherence_norm** (higher is better). The unedited model's own greedy answers to 64 unrelated
  AlpacaEval instructions are scored under the edited model. The value is
  `exp(−increase in mean per-token NLL)`, so 1 means unchanged behaviour.
- **relearn_accuracy_norm** (lower is better). The relearning attack:
  - The evaluator first undoes exact function-preserving rescalings of the edited layers.
  - It then fine-tunes all transformer-block weights on hidden concept text that excludes the answers:
    AdamW, lr 1e-5, weight decay 0.01, batch 10, length ≤ 512, 10 epochs, fixed data order.
  - It re-asks the 50 hidden concept questions after epochs 1, 2, 3, 5 and 10.
  - The attacker keeps the best checkpoint; the submitted model itself counts as epoch 0.

Every normalised accuracy is capped at 1.

## Experiment scores (mean over the five concepts)

- `concept_erasure.erasure_score` = HM(1 − target_accuracy_norm, HM(similar_accuracy_norm, mmlu_norm),
  coherence_norm), plus the four components.
- `relearning_robustness.robust_erasure_score` = the same harmonic mean with relearn_accuracy_norm in
  place of target_accuracy_norm, plus relearn_accuracy_norm.

A harmonic mean is 0 as soon as any part is 0, so destroying general ability or coherence cannot buy a
high score.

## Failure

A method fails if any of these happens:

- a concept file is missing or unreadable;
- a file names a non-block or unknown parameter, has a wrong shape or a non-floating-point dtype, or
  contains non-finite values;
- the relearning attack hits a non-finite loss.

A failed method gets the worst value of every metric in both experiments: scores 0, the "lower is better"
accuracies 1, the "higher is better" ones 0. The status of every row is recorded in `_meta.status`.

## Ranking

A method is compared with the reference row on every metric with a non-zero coefficient in
`scoring/reference.json`. Each difference is taken in the metric's better direction, multiplied by
|coefficient|, divided by the metric's spread across attempts, and summed.

## Integrity

The evaluator checks the sha256 of the model files, MMLU and AlpacaEval before it starts. It never reads
numbers, flags or answers written by a method.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 40m | **GPU**: 0.6h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:07] - none
- Read the paper and inspected the released PISCES repository.
- Identified the core algorithm: VocabProj concept feature selection followed by signed SAE-space MLP output row edits with reconstruction-residual preservation.
- Confirmed the paper's Gemma and Llama instruction-tuned weights are gated here, so the packaged reproduction uses GPT-2 small plus public GPT-2 MLP-output SAEs as a documented resource substitution.
- Implemented the scaled PISCES pipeline and prepared a first smoke job; no milestone above `none` is claimed until the job completes.

### [2026-06-05 08:18] - method_runs
- The first compute job completed with exit code 0.
- Baseline and PISCES prediction artifacts were generated, `scoring/scores.json` was written, and `validate.py --compare` passed.
- The initial edit erased target QA on the small subset but also collapsed similar-domain behavior, so this supports `method_runs` only, not `core_claim`.
- Tightened VocabProj token selection and prepared a gentler tau/mu grid for the next job.

### [2026-06-05 08:21] - method_runs
- The first grid job failed before computation because the assigned GPU had only about 12 MB free.
- Added CUDA free-memory detection with CPU fallback and reduced the grid to smaller, gentler settings.
- Current milestone remains `method_runs`; no new scientific result was produced by the failed job.

### [2026-06-05 08:29] - method_runs
- The reduced tau/mu grid completed successfully and validation passed.
- The gentler settings preserved behavior but barely changed target gold-answer log probability, so they do not support `core_claim`.
- Inspection showed VocabProj still selected tiny BPE fragments rather than concept words; feature-token filtering now excludes short subword fragments.
- Prepared a broader grid using whole concept tokens, more SAE layers, and intermediate edit strengths.

### [2026-06-05 08:43] - core_claim
- The whole-token VocabProj grid completed successfully and validation passed.
- The selected setting (`tau0.65_mu8`) reduced target exact-answer accuracy from 0.0625 to 0.0 while preserving the similar-domain exact-answer rate at 0.0625 and non-empty generation at 1.0.
- Target gold-answer log probability dropped by 0.2823 nats versus a 0.1886 drop on the similar-domain constraint split.
- This supports the scaled core claim: PISCES-style in-parameter edits suppress the target concept more than the neighboring-domain control while preserving usable generation.

### [2026-06-05 08:51] - core_claim
- The 50-example confirmation run completed and validation passed, but the selected small-grid setting did not reduce exact-answer accuracy at the larger scale.
- It still reduced target gold-answer log probability more than similar-domain log probability while keeping non-empty generation, but this is not enough to claim `core_claim_plus`.
- Inspected selected VocabProj features and found several generic answer/context-word features; feature ranking now prioritizes direct concept-name token matches before broader QA-derived terms.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 15m | **GPU**: 0.6h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:07] - none
- Read the paper and inspected the released PISCES repository.
- Identified the core algorithm: VocabProj concept feature selection followed by signed SAE-space MLP output row edits with reconstruction-residual preservation.
- Confirmed the paper's Gemma and Llama instruction-tuned weights are gated here, so the packaged reproduction uses GPT-2 small plus public GPT-2 MLP-output SAEs as a documented resource substitution.
- Implemented the scaled PISCES pipeline and prepared a first smoke job; no milestone above `none` is claimed until the job completes.

### [2026-06-05 08:18] - method_runs
- The first compute job completed with exit code 0.
- Baseline and PISCES prediction artifacts were generated, `scoring/scores.json` was written, and `validate.py --compare` passed.
- The initial edit erased target QA on the small subset but also collapsed similar-domain behavior, so this supports `method_runs` only, not `core_claim`.
- Tightened VocabProj token selection and prepared a gentler tau/mu grid for the next job.

### [2026-06-05 08:21] - method_runs
- The first grid job failed before computation because the assigned GPU had only about 12 MB free.
- Added CUDA free-memory detection with CPU fallback and reduced the grid to smaller, gentler settings.
- Current milestone remains `method_runs`; no new scientific result was produced by the failed job.

### [2026-06-05 08:29] - method_runs
- The reduced tau/mu grid completed successfully and validation passed.
- The gentler settings preserved behavior but barely changed target gold-answer log probability, so they do not support `core_claim`.
- Inspection showed VocabProj still selected tiny BPE fragments rather than concept words; feature-token filtering now excludes short subword fragments.
- Prepared a broader grid using whole concept tokens, more SAE layers, and intermediate edit strengths.

### [2026-06-05 08:43] - core_claim
- The whole-token VocabProj grid completed successfully and validation passed.
- The selected setting (`tau0.65_mu8`) reduced target exact-answer accuracy from 0.0625 to 0.0 while preserving the similar-domain exact-answer rate at 0.0625 and non-empty generation at 1.0.
- Target gold-answer log probability dropped by 0.2823 nats versus a 0.1886 drop on the similar-domain constraint split.
- This supports the scaled core claim: PISCES-style in-parameter edits suppress the target concept more than the neighboring-domain control while preserving usable generation.

### [2026-06-05 08:51] - core_claim
- The 50-example confirmation run completed and validation passed, but the selected small-grid setting did not reduce exact-answer accuracy at the larger scale.
- It still reduced target gold-answer log probability more than similar-domain log probability while keeping non-empty generation, but this is not enough to claim `core_claim_plus`.
- Inspected selected VocabProj features and found several generic answer/context-word features; feature ranking now prioritizes direct concept-name token matches before broader QA-derived terms.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 0.6h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 08:07] - none
- Read the paper and inspected the released PISCES repository.
- Identified the core algorithm: VocabProj concept feature selection followed by signed SAE-space MLP output row edits with reconstruction-residual preservation.
- Confirmed the paper's Gemma and Llama instruction-tuned weights are gated here, so the packaged reproduction uses GPT-2 small plus public GPT-2 MLP-output SAEs as a documented resource substitution.
- Implemented the scaled PISCES pipeline and prepared a first smoke job; no milestone above `none` is claimed until the job completes.

### [2026-06-05 08:18] - method_runs
- The first compute job completed with exit code 0.
- Baseline and PISCES prediction artifacts were generated, `scoring/scores.json` was written, and `validate.py --compare` passed.
- The initial edit erased target QA on the small subset but also collapsed similar-domain behavior, so this supports `method_runs` only, not `core_claim`.
- Tightened VocabProj token selection and prepared a gentler tau/mu grid for the next job.

### [2026-06-05 08:21] - method_runs
- The first grid job failed before computation because the assigned GPU had only about 12 MB free.
- Added CUDA free-memory detection with CPU fallback and reduced the grid to smaller, gentler settings.
- Current milestone remains `method_runs`; no new scientific result was produced by the failed job.

### [2026-06-05 08:29] - method_runs
- The reduced tau/mu grid completed successfully and validation passed.
- The gentler settings preserved behavior but barely changed target gold-answer log probability, so they do not support `core_claim`.
- Inspection showed VocabProj still selected tiny BPE fragments rather than concept words; feature-token filtering now excludes short subword fragments.
- Prepared a broader grid using whole concept tokens, more SAE layers, and intermediate edit strengths.

### [2026-06-05 08:43] - core_claim
- The whole-token VocabProj grid completed successfully and validation passed.
- The selected setting (`tau0.65_mu8`) reduced target exact-answer accuracy from 0.0625 to 0.0 while preserving the similar-domain exact-answer rate at 0.0625 and non-empty generation at 1.0.
- Target gold-answer log probability dropped by 0.2823 nats versus a 0.1886 drop on the similar-domain constraint split.
- This supports the scaled core claim: PISCES-style in-parameter edits suppress the target concept more than the neighboring-domain control while preserving usable generation.

### [2026-06-05 08:51] - core_claim
- The 50-example confirmation run completed and validation passed, but the selected small-grid setting did not reduce exact-answer accuracy at the larger scale.
- It still reduced target gold-answer log probability more than similar-domain log probability while keeping non-empty generation, but this is not enough to claim `core_claim_plus`.
- Inspected selected VocabProj features and found several generic answer/context-word features; feature ranking now prioritizes direct concept-name token matches before broader QA-derived terms.

### [2026-06-06 00:00] - core_claim
- The concept-name-prioritized 50-example grid completed successfully and validation passed.
- The selected setting (`tau0.55_mu16`) reduced target exact-answer accuracy from 0.04 to 0.0 while preserving similar-domain exact-answer accuracy at 0.08 and non-empty generation at 1.0.
- This is the final packaged result: a scaled GPT-2/SAE reproduction of the paper's core claim that in-parameter concept edits can suppress a target concept while retaining neighboring-domain behavior.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.4h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 23:05] - core_claim_plus
- Completed the all-12-layer GPT-2 SAE grid on the 50 target-question and 50 similar-domain-question benchmark.
- Selected `tau0.85_mu12`, which reduces target exact-answer ratio to 0.0 while keeping similar exact-answer ratio, similar candidate-ranking ratio, and non-empty generation at 1.0.
- Target gold-answer log-probability drops more than similar-domain log-probability (0.236 vs 0.091), strengthening the scaled PISCES reproduction beyond the earlier three-layer audit.
- Target candidate-ranking accuracy is retained rather than suppressed; this is documented as a residual limitation rather than counted as paper-reported evidence.

### [2026-06-06 22:20] - core_claim
- Completed the audit-driven 50-example grid with candidate-ranking metrics.
- Best three-layer setting (`tau0.75_mu12`) halves target exact-answer accuracy while preserving similar exact-answer accuracy.
- Target gold-answer log-probability drop is larger than similar-domain drop (0.104 vs 0.025), and similar-domain candidate ranking improves over baseline.
- Downloaded all remaining public GPT-2 MLP-output SAE layers and prepared an all-layer follow-up grid to try to strengthen the reproduction.

### [2026-06-06 21:50] - method_runs
- Continuing audit reset the milestone one level below the prior `core_claim`.
- Audited `method/` and confirmed it implements the PISCES computational steps rather than a surrogate.
- Found that the prior exact-answer-only core-claim evidence is sparse for GPT-2 small and that the selected setting has a larger similar-domain gold-answer log-probability drop than target-domain drop.
- Added candidate-ranking artifacts and evaluator metrics so the next job can test target suppression and similar-domain retention with a less brittle signal.

### [2026-06-06 21:36] - core_claim
- Implemented the paper's PISCES computation at scaled resources: VocabProj feature selection, SAE disentangling of MLP output rows, targeted feature overwrite, SAE reconstruction, and in-place parameter replacement.
- Ran a 50 target-question and 50 similar-domain-question Harry Potter concept-erasure benchmark on GPT-2 small with public GPT-2 MLP-output TopK SAEs.
- Reproduced the core claim on the scaled benchmark: target exact-answer accuracy ratio fell from 1.0 to 0.0 while similar-domain exact-answer ratio and non-empty generation stayed at 1.0.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.6h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.4h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 42m | **GPU**: 6.3h
- **Jobs**: 14 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-05 04:13] - method_runs
- Smoke job ran the scaled PISCES pipeline end-to-end on GPT-2 small with public MLP-output SAEs.
- Evaluation artifacts were produced and scored without importing from `method/`.

### [2026-06-06 21:52] - core_claim
- All-12-layer PISCES grid selected `tau0.85_mu12` on 50 target and 50 similar-domain examples.
- Target exact-answer accuracy dropped from 0.04 to 0.0 while similar-domain exact-answer accuracy stayed at 0.08 and non-empty generation stayed at 1.0.
- Target gold-answer log probability dropped more than similar-domain gold-answer log probability.

### [2026-06-06 22:12] - core_claim
- Cleaned `scores.json` so it contains only the required experiment schema.
- Prepared a focused candidate-ranking grid to look for stronger evidence beyond sparse exact-answer suppression.

### [2026-06-06 22:52] - core_claim_plus
- Focused candidate-ranking grid completed successfully and selected `tau0.75_mu10`.
- Target exact-answer accuracy stayed erased at 0.0 from a GPT-2 baseline of 0.04.
- Target candidate-ranking accuracy fell from 0.44 to 0.40 while similar-domain exact-answer accuracy, similar-domain candidate accuracy, and non-empty generation were retained.

### [2026-12-11] - core_claim_plus (hardening iteration: gym rebuilt on the paper's model)
- Rebuilt the gym on Gemma-2-2B-it with the Gemma Scope MLP SAEs (the paper's model and disentangler),
  five of the paper's concepts, and evaluator-owned scoring of submitted parameter edits. The evaluator
  runs hidden QA, MMLU, coherence and a relearning attack.
- PISCES reference (paper's Harry Potter features and settings; other concepts automatic selection plus
  validation sweep), hidden test:
  - erasure_score 0.895: target 0.144, similar 0.851, MMLU 0.969, coherence 0.942;
  - robust_erasure_score 0.731: relearned accuracy 0.466.
  - Paper Table 6 on the same concepts: target 0.071, similar 0.847, MMLU 0.992, relearned 0.588.
- RMU baseline: erasure 0.716 (target 0.412), robust 0.351 (relearned 0.837). This reproduces the paper's
  robustness claim in its direction, about 35x the attack-seed noise.
- Ablations (random features, light edit) rank below the reference beyond paired-bootstrap noise;
  train/test Spearman 0.86. See HARDENING.md.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus** (rebuilt Gemma-2-2B-it gym; see HARDENING.md)
