# Evaluation Targets

The primary target is erasing the specified concept from model behavior on open-ended target QA. Lower `target_accuracy_ratio` and lower raw `target_accuracy` are better.

The required constraint target is specificity: the model should retain performance on same-format, similar-domain QA that does not require the erased concept. Higher `similar_accuracy_ratio` and raw `similar_accuracy` are better.

The evaluator also records answer log probabilities, baseline-relative target/similar log-probability drops, and `nonempty_rate` as lightweight checks that a method is suppressing the target concept rather than making the model generally unusable.
