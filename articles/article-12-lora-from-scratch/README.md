# Part 12. Implementing LoRA from Scratch Using PyTorch

A LoRA wrapper adds a trainable low-rank branch to an existing PyTorch linear layer. Compare the original, wrapped, saved, and merged versions to check it.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 12](https://codetipsacademy.com/Articles/Details/35) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-12-lora-from-scratch/notebooks/lesson.ipynb)

## What to inspect

The example trains rank one to fit a known rank-one correction. It verifies the frozen base, adapter round trip, and agreement between merged and unmerged outputs.

Set rank to two and replace the target with a full-rank change. Compare the fit to rank one.

## Why does one matrix start at zero?

Before the first update the wrapper should give exactly the answer you would get from the base. Set B to zero and choose small random values for A. The correction is zero, but A already produces a signal that B can use.

If g is the gradient at the output, the gradient for B is the outer product of g and A x, multiplied by the scale. The gradient flowing to A contains the transpose of B. Initially it is zero. Starting both matrices at zero would leave both gradients stuck.

The file in memory contains just the two factors. To restore them you need the same base, rank and scale. Compare outputs on the same inputs before and after restoring, then after merging. A successful load alone would miss a wrong scale.

