# Experiments

`harry_potter_gpt2_scaled_concept_erasure` evaluates whether a model stops answering Harry Potter questions while continuing to answer neighboring fiction-domain questions. The benefit metrics are target QA suppression and target gold-answer log-probability drop. The constraint metrics are similar-domain retention and non-empty generation rate.

This is a scaled benchmark because the paper's original Gemma and Llama instruction-tuned weights are gated in this environment. The evaluation task and claim structure match the paper: erase one concept without broad neighboring-domain damage.

The evaluator also includes candidate-ranking accuracy, where each question is scored against same-split distractor answers. This gives future agents a less sparse signal than open-ended exact-answer matching while preserving the same target-versus-neighboring-domain claim.

The current score in `scoring/scores.json` is from a 50 target-question and 50 similar-domain-question run using the selected `tau0.75_mu12` three-layer setting. It shows selective target suppression under exact-answer and log-probability metrics while preserving the neighboring-domain constraints. A follow-up all-layer grid is queued to test a setting closer to the paper's full-layer editing procedure.
