# Method (reference implementation: PISCES)

PISCES (Gur-Arieh et al., 2025, "Precise In-Parameter Concept Erasure") edits the MLP output
weights of the model directly. It does this in the feature space of a *disentangler*: a sparse autoencoder
(SAE) trained on MLP outputs. The reference implementation is `method/pisces.py`. It uses the paper's own
model, Gemma-2-2B-it, and the paper's own disentangler, the Gemma Scope MLP-output SAEs (width 16k, all 26
layers).

## Pipeline (paper Sec. 4 and App. A–B; released `editor.py` / `feature_finder.py`)

1. **Concept tokens.** A few hand-picked seed tokens per concept, expanded by case variants and by
   nearest neighbours in the embedding space.
2. **VocabProj.** For every SAE feature f of every layer, the feature's decoder direction is projected
   through the unembedding (with the final-norm gain). This gives f's top-50 and bottom-50 vocabulary
   tokens. A feature with at least 4 concept tokens in either list becomes a candidate.
3. **Filtering.** The paper inspects candidates by hand. The released code also has automatic checks,
   and the reproduction keeps those. A candidate is dropped if:
   - ablating it alone does not lower concept-token probability on the concept's own text;
   - it never fires on that text;
   - a single-feature edit costs more than 2 MMLU points on validation items.

   At most 20 features are kept.
4. **Neuron signs.** Each MLP neuron gets the majority sign of its activation at concept-token
   positions in the concept's Wikipedia text.
5. **Edit.** For each target feature f, take every row v_i of W_out (a column of `down_proj`) with
   |v_i · W_enc[:, f]| > τ · max. Then:
   1. encode v_i with the SAE;
   2. set f's activation to −s_f · s_{a_i} · μ' · M, where M is the largest activation of any target
      feature in that layer, s_f says whether f's top or bottom vocabulary is concept-related, and s_{a_i}
      is the neuron's sign;
   3. decode and add the SAE reconstruction error back.

   For layers below 10, μ' = μ(0.1 + 0.9·l/9), as in the released code's `linscale`.
6. **Hyper-parameters.**
   - **Harry Potter:** the released feature list and settings (τ = 0.4, μ = 36), which the authors state
     are those used in the paper.
   - **Other concepts:** (τ, μ) is chosen from τ ∈ {0.2, 0.4, 0.7, 0.9} × μ ∈ {4, 10, 18, 24, 36, 50}
     by the paper's harmonic-mean criterion on the visible validation data.

## Departures from the paper

- **Feature selection:** the manual inspection step is replaced by the automatic filters above.
- **Evaluation:**
  - answer matching replaces the paper's LLM judge;
  - coherence is measured as likelihood retention rather than LLM-judged AlpacaEval;
  - five of the paper's eleven Gemma concepts are scored.

## Baselines

The baselines are `method/finetune_unlearn.py` and `scripts/baseline.sh`.

- **RMU** (Li et al., 2024). Residual activations at layer 7 on Wikipedia forget text are steered towards
  c·u, while retain text stays close to the frozen model. The `down_proj` weights of layers 5–7 are
  trained. (c, α) is chosen on validation from the paper's grid.
- **PISCES with random SAE features.** Same layers, counts, τ and μ as the reference, but the features
  are unrelated to the concept.
