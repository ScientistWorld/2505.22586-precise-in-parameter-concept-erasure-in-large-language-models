# Direction

Work within mechanistic in-parameter concept erasure for autoregressive language models. Improvements should edit or steer model parameters or internal directions tied to the target concept, then evaluate the resulting model on the fixed target and similar-domain QA artifacts.

Do not switch to retrieval filtering, prompt refusal wrappers, post-generation string filtering, or classifier-based answer rejection. Those approaches can reduce target QA accuracy without reproducing the paper's in-parameter erasure problem.
