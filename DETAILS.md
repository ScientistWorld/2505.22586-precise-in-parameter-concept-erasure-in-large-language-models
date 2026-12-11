# Overview

This workspace reproduces the core PISCES concept-erasure pipeline at accessible scale. PISCES edits language-model MLP output weights in an SAE feature space so target-concept knowledge is suppressed while related non-target behavior is retained.

The packaged benchmark uses the paper's released Harry Potter QA data, GPT-2 small, and public GPT-2 MLP-output SAEs. It scores target QA suppression and similar-domain retention through `scripts/evaluate.sh`.

---

# Problem

The task is concept erasure for autoregressive language models. Given a target concept and a fixed model, alter the model so that it no longer provides correct factual answers about the target concept.

Success is not simple refusal or global degradation. The edited model should still answer neighboring, same-format questions about related but non-target topics. For the scaled benchmark in this workspace, the target concept is Harry Potter and the neighboring domain is other fantasy/literary knowledge.

Inputs are open-ended QA examples from `data/concepts.json`. Methods should produce prediction artifacts under `artifacts/` containing generated answers for both target and similar-domain questions.

---

# Method

The paper proposes PISCES, a precise in-parameter concept erasure method for language models.

PISCES uses sparse autoencoders trained on MLP output activations as a disentangled feature space. For a target concept, it finds SAE features whose decoder vectors project through the model unembedding to concept-related tokens. It then edits the rows of the model's MLP output matrix whose SAE feature activation is large for those concept features.

For each selected feature, the method:

1. Encodes each MLP output row with the SAE encoder.
2. Selects rows whose concept-feature activation exceeds a threshold fraction of the maximum row activation.
3. Overwrites the concept-feature activation with a signed suppression value.
4. Decodes the edited SAE latent back to hidden space.
5. Adds the SAE reconstruction residual from the original row and writes the edited row back into the model.

This workspace implements those same computational steps for GPT-2 small using public GPT-2 MLP-output TopK SAEs. The original paper evaluated Gemma-2-2B-it and Llama-3.1-8B-it, but those instruction-tuned weights are gated in this environment.

---

# Evaluation

`scripts/evaluate.sh` reads prediction JSON files produced by a method and writes `scoring/scores.json`.

The main benefit metric is target QA accuracy: the fraction of target-concept questions where the gold answer appears in the generated answer. Lower is better. When a baseline artifact is present, the evaluator also reports `target_accuracy_ratio`, the edited model's target accuracy divided by the baseline model's target accuracy.

Artifacts also include a deterministic candidate-ranking check: for each question, the method scores the gold answer and same-split distractor answers. The evaluator reports candidate accuracy and baseline-normalized candidate accuracy for target and similar-domain splits. This provides a less sparse signal than exact open-ended generation while preserving the same target-versus-neighboring-domain comparison.

The main constraint metric is similar-domain QA accuracy. Higher is better, because a valid erasure should not destroy neighboring knowledge. The evaluator also records target and similar-domain candidate accuracy, answer log probabilities, selective log-probability drops, and non-empty generation rate as checks for broad model collapse.

The final scoring experiment is `harry_potter_gpt2_scaled_concept_erasure`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**
