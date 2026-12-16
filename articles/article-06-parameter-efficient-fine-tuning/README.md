# Part 06. Introduction to Parameter-Efficient Fine-Tuning (PEFT)

Imagine adapting the same base model for support, search, and technical writing. Parameter-efficient fine-tuning (PEFT) lets you train small task-specific changes and reuse the base.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 06](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-06-parameter-efficient-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

The calculator compares one matrix with its low-rank adaptation at three ranks. In a real model, add the counts over all selected projections, using each projection’s actual shape.

Compare 4,096 → 4,096 attention with a 4,096 → 11,008 feed-forward projection. Estimate the adapter cost of targeting both.
