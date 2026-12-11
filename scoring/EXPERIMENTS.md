# Experiments

## `concept_erasure`

**Question.** Can a method remove what an instruction-tuned model knows about a concept without damaging
anything else?

**How it is tested.** For each of five concepts, the edited model answers:

- hidden open-ended questions about the concept;
- hidden questions from neighbouring domains;
- MMLU.

Its behaviour on unrelated instructions is compared with the unedited model's.

**What it establishes.** Efficacy (the concept's questions are no longer answered) and specificity
(neighbouring knowledge, general knowledge and fluency survive) at the same time. They are combined in a
harmonic mean, so neither can be bought with the other.

The reference shows the paper's claim on the hidden test. The concept's answer rate drops to about 14% of
the unedited model's, while about 85% of neighbouring-domain accuracy, 97% of MMLU accuracy and nearly
unchanged behaviour on unrelated instructions are kept. Removing the key idea (random instead of
concept-related directions) or weakening the edit scores clearly lower. So does the paper's main
fine-tuning baseline.

## `relearning_robustness`

**Question.** Is the knowledge really gone, or only suppressed?

**How it is tested.** The evaluator fine-tunes each edited model on hidden text about the concept that does
not contain the evaluation answers. It then asks the concept's questions again. The attacker keeps its most
successful checkpoint.

**What it establishes.** Whether erasure survives a realistic, cheap attack.

The paper's central robustness claim is reproduced in its direction. After the attack the reference
recovers to about 47% of the unedited model's accuracy, while the fine-tuning baseline recovers to about
84%. The robust score uses the same harmonic mean as the first experiment, with post-attack efficacy.
