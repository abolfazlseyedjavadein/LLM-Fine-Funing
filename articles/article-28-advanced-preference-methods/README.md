# Part 28. Advanced Preference Optimization Methods

Different preference methods answer different data and compute questions. Start by asking what you actually know about the responses and whether scoring a reference is feasible.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 28](https://codetipsacademy.com/Articles/Details/51) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-28-advanced-preference-methods/notebooks/lesson.ipynb)

## What to inspect

The lab compares how a sum and an average rank a short and a longer response, then calculates a SimPO-style scalar pair loss with a target margin.

Construct two answers with identical average log probability and different lengths. Predict how summed scores rank them.

## Can a longer answer win?

One candidate has two tokens with log probability −0.8 each. Another has five at −0.4 each. Adding gives −1.6 and −2.0. The short response wins on joint probability. Averaging gives −0.8 and −0.4. The long response wins per token.

The example uses the longer answer as chosen. Multiply its average advantage of 0.4 by two and subtract the target margin 0.4. The remaining 0.4 goes into the pair loss. At equal average scores the target margin would still demand improvement.

SimPO uses length-normalized scores without a separate reference. IPO aims for a finite preference gap. ORPO couples likelihood on chosen answers with an odds comparison. KTO can use individual good or bad labels. Start by checking which labels your reviewers actually provided.

