# Problem

The task is concept erasure for autoregressive language models. Given a target concept and a fixed model, alter the model so that it no longer provides correct factual answers about the target concept.

Success is not simple refusal or global degradation. The edited model should still answer neighboring, same-format questions about related but non-target topics. For the scaled benchmark in this workspace, the target concept is Harry Potter and the neighboring domain is other fantasy/literary knowledge.

Inputs are open-ended QA examples from `data/concepts.json`. Methods should produce prediction artifacts under `artifacts/` containing generated answers for both target and similar-domain questions.
