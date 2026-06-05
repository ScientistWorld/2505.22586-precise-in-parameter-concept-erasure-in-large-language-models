# Overview

This workspace reproduces the core PISCES concept-erasure pipeline at accessible scale. PISCES edits language-model MLP output weights in an SAE feature space so target-concept knowledge is suppressed while related non-target behavior is retained.

The packaged benchmark uses the paper's released Harry Potter QA data, GPT-2 small, and public GPT-2 MLP-output SAEs. It scores target QA suppression and similar-domain retention through `scripts/evaluate.sh`.
