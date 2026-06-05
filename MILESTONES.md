# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-06-05 08:07] - none
- Read the paper and inspected the released PISCES repository.
- Identified the core algorithm: VocabProj concept feature selection followed by signed SAE-space MLP output row edits with reconstruction-residual preservation.
- Confirmed the paper's Gemma and Llama instruction-tuned weights are gated here, so the packaged reproduction uses GPT-2 small plus public GPT-2 MLP-output SAEs as a documented resource substitution.
- Implemented the scaled PISCES pipeline and prepared a first smoke job; no milestone above `none` is claimed until the job completes.
