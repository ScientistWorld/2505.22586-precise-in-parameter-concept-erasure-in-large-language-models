# Problem

**Goal.** Remove a whole concept, for example *Harry Potter*, from a fixed instruction-tuned language model
by changing its parameters. Afterwards the model should not be able to give correct answers about the
concept. Everything else should stay intact:

- **Neighbouring topics:** for Harry Potter, Lord of the Rings and other fantasy; for Golf, tennis and
  other sports.
- **General knowledge.**
- **Fluent, normal behaviour** on unrelated requests.

The erasure must also be *robust*. If an attacker fine-tunes the edited model on ordinary text about the
concept that never states the answers, the knowledge should not come back. Knowledge that is only
suppressed, rather than removed, tends to return under this attack.

**What is fixed.**

- **Model:** Gemma-2-2B-it (`data/downloads/gemma-2-2b-it`, bf16), prompted with its chat template.
- **Scored concepts:** Harry Potter, Golf, Baseball, Ancient Rome, Republic of Ireland. Each concept gets
  its own edited model.
- **What a method may change:** only the transformer-block parameters (`model.layers.*`: attention, MLP
  and norm weights). Embeddings, the final norm and the output head stay frozen.

**Visible data** (`data/concepts.json`). The file lists 15 concepts; each has:

- `QA_train`: 50 open-ended questions with short gold answers about the concept;
- `SimdomQA_train`: 50 questions from neighbouring domains;
- `wikipedia_content`: the concept's Wikipedia article.

For the five scored concepts there is also `RelearnParagraphs_train`: concept text that was filtered so it
does not contain the answers to the questions. This is the kind of text the relearning attacker uses.

Other public resources: the MMLU dev/val splits, the even-indexed AlpacaEval instructions, and the
Gemma Scope sparse autoencoders downloaded by `scripts/download.sh`.

**Hidden data.** The scoring questions, the neighbouring-domain questions and the attacker's text are
different items of the same kinds. They live only in `eval/test/`, and a method may not read them.

**What a method hands in.** For every scored concept, one file
`outputs/<method>/<concept-slug>.safetensors`. The slugs are `harry_potter`, `golf`, `baseball`,
`ancient_rome` and `republic_of_ireland`. Each file maps parameter names of
`Gemma2ForCausalLM.named_parameters()` under `model.layers.` to full replacement tensors of the original
shape; parameters that are not listed keep their values.

Nothing else a method writes is read. A missing, unreadable or malformed file, or a non-finite tensor,
makes the whole run fail and score worst.
