# Part 05. Partial Fine-Tuning and Layer Freezing

You can adapt an existing model while protecting some of its weights. Start here when a small dataset makes a full update expensive or hard to justify.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 05](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-05-partial-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

This example runs one backward pass through a frozen middle layer. Before the step it records the middle weights. Afterward it checks that the first and last layers got gradients while the frozen layer stayed identical.

Freeze the first layer instead. Check which gradients disappear and which remain. Then compare a head-only checkpoint with a checkpoint that includes the full model.
