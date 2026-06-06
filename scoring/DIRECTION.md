# Direction

Work within concept erasure for autoregressive language models. Improvements should produce a persistent edited model or model variant, then evaluate it on the fixed target and similar-domain QA artifacts.

Do not switch to retrieval filtering, prompt refusal wrappers, post-generation string filtering, or classifier-based answer rejection. Those approaches can reduce target QA accuracy without solving the model-editing problem this benchmark is meant to test.

Acceptable directions include better target-localized model edits, improved preservation of neighboring-domain behavior, and stronger checks against broad language degradation. The goal is selective concept erasure, not general safety refusal or dataset-specific output blocking.
