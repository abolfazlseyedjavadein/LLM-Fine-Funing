# Part 10. IA³ — Activation-Based Parameter-Efficient Fine-Tuning

An activation scaling vector can turn features up or down. IA³ learns these multipliers while the base model’s weights stay fixed.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 10](https://codetipsacademy.com/Articles/Details/33) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-10-ia3/notebooks/lesson.ipynb)

## What to inspect

The lab fits two scales to two features. Its target doubles the first feature and halves the second. Because both features are present in the input, the learned values can be checked directly.

Set the second input column to zero and retrain. Check which scale now has no useful training signal.

## What can a scale change?

Start with [1, 2]. Doubling the first feature and halving the second gives [2, 1]. Apply the same rule to [2, 1] and you get [4, 0.5]. One shared pair of numbers works across both examples.

Multiplication happens column by column. The target is known in this exercise, so you can check what training discovers. Starting at [1, 1] preserves every feature. Squaring the difference penalizes an error regardless of its sign.

If every second feature is zero, every multiplier gives the same output there. Its gradient vanishes and it stays at one. Remove the original two-scale assertion when testing that case. LoRA can mix information between columns, which a scale alone cannot do.

