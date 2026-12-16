# Part 11. LoRA Explained from First Principles

LoRA adapts a weight matrix by learning a small correction. For one projection, you can calculate the correction on paper and see why it needs fewer numbers.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 11](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-11-lora-from-first-principles/notebooks/lesson.ipynb)

## What to inspect

The lab uses input [2, 1], A = [1, −1], and B = [2, 1] transposed. A compresses the input to 1. B expands this to [2, 1]. With scaling 0.5 and identity base weights, the adapted output is [3, 1.5].

Change the input to [1, 1] and predict the result of the low-rank branch.
