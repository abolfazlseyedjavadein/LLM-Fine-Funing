# Part 12. Implementing LoRA from Scratch Using PyTorch

A LoRA wrapper adds a trainable low-rank branch to an existing PyTorch linear layer. Compare the original, wrapped, saved, and merged versions to check it.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 12](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-12-lora-from-scratch/notebooks/lesson.ipynb)

## What to inspect

The example trains rank one to fit a known rank-one correction. It verifies the frozen base, adapter round trip, and agreement between merged and unmerged outputs.

Set rank to two and replace the target with a full-rank change. Compare the fit to rank one.
