# Method

The paper proposes PISCES, a precise in-parameter concept erasure method for language models.

PISCES uses sparse autoencoders trained on MLP output activations as a disentangled feature space. For a target concept, it finds SAE features whose decoder vectors project through the model unembedding to concept-related tokens. It then edits the rows of the model's MLP output matrix whose SAE feature activation is large for those concept features.

For each selected feature, the method:

1. Encodes each MLP output row with the SAE encoder.
2. Selects rows whose concept-feature activation exceeds a threshold fraction of the maximum row activation.
3. Overwrites the concept-feature activation with a signed suppression value.
4. Decodes the edited SAE latent back to hidden space.
5. Adds the SAE reconstruction residual from the original row and writes the edited row back into the model.

This workspace implements those same computational steps for GPT-2 small using public GPT-2 MLP-output TopK SAEs. The original paper evaluated Gemma-2-2B-it and Llama-3.1-8B-it, but those instruction-tuned weights are gated in this environment.
