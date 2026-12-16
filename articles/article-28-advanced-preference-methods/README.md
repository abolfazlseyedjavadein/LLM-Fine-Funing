# Part 28. Advanced Preference Optimization Methods

Different preference methods answer different data and compute questions. Start by asking what you actually know about the responses and whether scoring a reference is feasible.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 28](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-28-advanced-preference-methods/notebooks/lesson.ipynb)

## What to inspect

The lab compares how a sum and an average rank a short and a longer response, then calculates a SimPO-style scalar pair loss with a target margin.

Construct two answers with identical average log probability and different lengths. Predict how summed scores rank them.
