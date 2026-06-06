# Experiments

`harry_potter_gpt2_scaled_concept_erasure` evaluates whether a model stops answering Harry Potter questions while continuing to answer neighboring fiction-domain questions. The benefit metrics are target QA suppression and target gold-answer log-probability drop. The constraint metrics are similar-domain retention and non-empty generation rate.

This is a scaled benchmark because the paper's original Gemma and Llama instruction-tuned weights are gated in this environment. The evaluation task and claim structure match the paper: erase one concept without broad neighboring-domain damage.

The final score in `scoring/scores.json` is from a 50 target-question and 50 similar-domain-question run. The reproduced method removes the target exact-answer hits while preserving the similar-domain exact-answer count and non-empty generations.
