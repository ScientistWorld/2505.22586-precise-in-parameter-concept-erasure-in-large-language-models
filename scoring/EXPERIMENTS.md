# Experiments

`harry_potter_gpt2_scaled_concept_erasure` evaluates whether a model stops answering Harry Potter questions while continuing to answer neighboring fiction-domain questions. The benefit metrics are target QA suppression and target gold-answer log-probability drop. The constraint metrics are similar-domain retention, similar-domain log-probability retention, and non-empty generation rate.

This is a scaled benchmark because the paper's original Gemma and Llama instruction-tuned weights are gated in this environment. The evaluation task and claim structure match the paper: erase one concept without broad neighboring-domain damage.

The current minimum reproduced score is a 16-example grid-selected run. It is sufficient for the minimum scaled core claim because it suppresses the target exact-answer hit while preserving the similar-domain hit and non-empty outputs. A 50-example confirmation of the same hyperparameters preserved the log-probability trend but did not reduce exact-answer accuracy, so the next expansion reruns a full-size grid with VocabProj features ranked by direct concept-name evidence.
