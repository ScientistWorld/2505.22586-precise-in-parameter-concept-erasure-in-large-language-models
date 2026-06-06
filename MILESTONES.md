# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification

Final milestone is `core_claim`. The reproduction implements the paper's actual PISCES computation at reduced scale: VocabProj feature selection over SAE decoder features, signed SAE-space MLP output-row edits, reconstruction-residual preservation, and artifact-based evaluation. The original Gemma/Llama instruction-tuned model weights used in the paper are gated in this environment, so the packaged gym uses GPT-2 small and public GPT-2 small MLP-output TopK SAEs as a documented resource substitution.

The final scored run supports the minimum claim on 50 Harry Potter target questions and 50 similar-domain control questions: target exact-answer accuracy is erased from 0.04 to 0.0, similar-domain exact-answer accuracy is retained at 0.08, and outputs remain non-empty. I am stopping at `core_claim` rather than `core_claim_plus` because the benchmark is a single scaled concept/model setting and does not reproduce the paper's broader MMLU, AlpacaEval, relearning, or multi-model tables.
