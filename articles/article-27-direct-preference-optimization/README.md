# Part 27. Direct Preference Optimization (DPO)

Direct Preference Optimization (DPO) trains from a chosen and a rejected response. It looks at how the trainable policy changes their relative probabilities compared with a reference.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 27](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-27-direct-preference-optimization/notebooks/lesson.ipynb)

## What to inspect

The lab trains a small categorical policy on one preferred response pair. It shows a zero-margin loss of log(2), then checks that the preferred margin grows.

Change beta and compare the initial gradient magnitude. Design a held-out pair that reverses a style cue such as answer length.
