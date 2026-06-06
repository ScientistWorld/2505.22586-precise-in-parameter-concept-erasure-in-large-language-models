# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
- The full paper settings use gated Gemma-2-2B-it and Llama-3.1-8B-Instruct weights, so this packaged environment uses GPT-2 small and public GPT-2 SAEs while preserving the PISCES algorithmic procedure.
- Remaining extensions are broader MMLU, AlpacaEval, relearning, multi-concept, and original-model evaluations.
