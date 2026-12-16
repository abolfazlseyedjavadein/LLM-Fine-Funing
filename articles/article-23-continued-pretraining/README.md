# Part 23. Continued Pretraining and Domain Adaptation

Continued pretraining adapts a model to the language of a domain. A maintenance manual can supply useful terminology even when it contains no prompt-and-answer pairs.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 23](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-23-continued-pretraining/notebooks/lesson.ipynb)

## What to inspect

The lab learns smoothed next-word counts on general text, then adds a small set of maintenance sentences. It compares probabilities while leaving one maintenance sentence outside both training sets.

Add several general sentences to the adaptation mix. Compare how often the domain phrase wins against a general phrase.
