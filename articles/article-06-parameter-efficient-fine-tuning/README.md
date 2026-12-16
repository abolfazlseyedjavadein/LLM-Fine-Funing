# Part 06. Introduction to Parameter-Efficient Fine-Tuning (PEFT)

Imagine adapting the same base model for support, search, and technical writing. Parameter-efficient fine-tuning (PEFT) lets you train small task-specific changes and reuse the base.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 06](https://codetipsacademy.com/Articles/Details/29) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-06-parameter-efficient-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

The calculator compares one matrix with its low-rank adaptation at three ranks. In a real model, add the counts over all selected projections, using each projection’s actual shape.

Compare 4,096 → 4,096 attention with a 4,096 → 11,008 feed-forward projection. Estimate the adapter cost of targeting both.

## How can two matrices cost less than one?

Take eight inputs and six outputs. A dense layer needs 8 × 6 = 48 weights. Send the eight inputs through two intermediate values and then expand those two to six outputs. The two maps need 16 + 12 = 28 weights.

Those 28 values describe a correction added to the existing layer. With rank four the correction would cost 32 + 24 = 56 values, already more than the original 48. A low-rank method saves parameters only when the intermediate width is small enough.

In the script, rank eight at width 4,096 means 65,536 trainable numbers. Divide by 16,777,216 to get about 0.39%. You still need the frozen model in memory, and the forward pass still processes every token.

