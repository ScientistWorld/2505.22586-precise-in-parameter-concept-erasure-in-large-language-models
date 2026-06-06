# Direction

Work within mechanistic in-parameter concept erasure for autoregressive language models. Improvements should edit model parameters or internal model directions tied to the target concept, then evaluate the resulting edited model on the fixed target and similar-domain QA artifacts.

Do not switch to retrieval filtering, prompt refusal wrappers, post-generation string filtering, or classifier-based answer rejection. Those approaches can reduce target QA accuracy without reproducing the paper's in-parameter erasure problem.

Acceptable directions include better concept-feature selection, improved signed edit magnitudes, row-selection thresholds, layer selection, SAE feature aggregation, or other parameter-editing variants that remain in the same family as the paper's approach. The goal is selective concept erasure, not general safety refusal or dataset-specific output blocking.
