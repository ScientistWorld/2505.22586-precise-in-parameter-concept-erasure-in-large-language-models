# Experiments

`harry_potter_gpt2_scaled_concept_erasure` evaluates whether a model stops answering Harry Potter questions while continuing to answer neighboring fiction-domain questions. The benefit metrics are target QA suppression and target gold-answer log-probability drop. The constraint metrics are similar-domain retention and non-empty generation rate.

This is a scaled benchmark because the paper's original Gemma and Llama instruction-tuned weights are gated in this environment. The evaluation task and claim structure match the paper: erase one concept without broad neighboring-domain damage.

The evaluator also includes candidate-ranking accuracy, where each question is scored against same-split distractor answers. This gives future agents a less sparse diagnostic signal than open-ended exact-answer matching while preserving the same target-versus-neighboring-domain claim. The paper did not report this candidate-ranking metric, so it is used only for this gym's scaled reproduction.

The current score in `scoring/scores.json` is from a 50 target-question and 50 similar-domain-question run using the selected `tau0.85_mu12` setting over all 12 public GPT-2 MLP-output SAE layers. It shows complete target exact-answer suppression and larger target than similar-domain gold-answer log-probability drop while preserving neighboring-domain exact-answer, candidate-ranking, and non-empty-generation constraints. Target candidate-ranking accuracy is not suppressed in this selected run, which remains the main residual limitation of the scaled benchmark.
