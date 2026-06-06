# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 21:36] - core_claim
- Implemented the paper's PISCES computation at scaled resources: VocabProj feature selection, SAE disentangling of MLP output rows, targeted feature overwrite, SAE reconstruction, and in-place parameter replacement.
- Ran a 50 target-question and 50 similar-domain-question Harry Potter concept-erasure benchmark on GPT-2 small with public GPT-2 MLP-output TopK SAEs.
- Reproduced the core claim on the scaled benchmark: target exact-answer accuracy ratio fell from 1.0 to 0.0 while similar-domain exact-answer ratio and non-empty generation stayed at 1.0.

## Stop Justification
- Completed at milestone `core_claim`.
- The full paper settings use gated Gemma-2-2B-it and Llama-3.1-8B-Instruct weights, so this packaged environment uses GPT-2 small and public GPT-2 SAEs while preserving the PISCES algorithmic procedure.
- Remaining extensions are broader MMLU, AlpacaEval, relearning, multi-concept, and original-model evaluations.
