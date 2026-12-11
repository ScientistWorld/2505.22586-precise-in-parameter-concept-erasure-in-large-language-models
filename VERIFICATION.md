# Verification Report

This report covers the final (hardening) iteration. Earlier verification of the GPT-2-small scaled gym is
superseded: REDTEAM.md showed that gym trusted method-written numbers and ranked weaker methods higher.

## Checks performed

- **Implementation fidelity.**
  - `method/pisces.py` implements the paper's computational steps on the paper's model and disentangler:
    VocabProj candidate features, majority neuron signs, SAE-space row edit with reconstruction error
    added back, and `linscale`.
  - Harry Potter uses the released feature list (τ = 0.4, μ = 36).
  - Departure: manual feature inspection is replaced by the released code's automatic filters.
- **Reference results** (hidden test):
  - PISCES: erasure 0.895, robust 0.731, relearned accuracy 0.466;
  - RMU: erasure 0.716, robust 0.351, relearned accuracy 0.837.
  - This is the paper's direction (paper Table 1: relearned 0.515 vs 0.794).
- **Scoring integrity.**
  - Failed, partial, NaN and non-block submissions all score worst.
  - Forged metric files are ignored.
  - The baseline is measured in-run.
  - Inputs are checksummed.
  - `evaluate_test.sh` removes any stale score file first.
- **Noise.**
  - The paired bootstrap separates every weaker method from the reference.
  - The attack-seed effect is about 0.01, against a PISCES − RMU effect of 0.37.
  - Repeated scoring is bit-identical.
- **Structure.** `python validate.py` passes. The only remaining warning is a false-positive heuristic;
  see HARDENING.md §5.

## Final judgment

The gym is a working research environment for in-parameter concept erasure:

- `scripts/run.sh` reproduces the stored reference scores end to end;
- future methods are scored only on what they change in the model;
- shortcuts found by the red team are closed or documented as residual risks (HARDENING.md).
