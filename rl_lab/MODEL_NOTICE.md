# MiniLM model attribution

The projection files in [results](results/), [practice](practice/) and
[my_run](my_run/) are derived from
[sentence-transformers/paraphrase-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2/tree/c9a2bfebc254878aee8c3aca9e6844d5bbb102d1).
The base model is distributed under the [Apache License 2.0](Apache-2.0.txt).

These files contain the modified weight and bias of the output projection
in transformer block six. The lab fine-tuned those tensors with REINFORCE
on synthetic lecture questions. Each run's `run.json` records its settings.
The remaining base model weights and tokenizer are downloaded separately.
