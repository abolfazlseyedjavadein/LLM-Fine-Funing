# Part 22. Supervised Fine-Tuning (SFT)

Supervised fine-tuning, or SFT, teaches a model from examples of the answers you want. The training signal is the target answer token at each scored position.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 22](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-22-supervised-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab trains a tiny bigram model with a manual masked objective. It compares the probability of the reply token after an assistant marker before and after the update.

Move the first reply one token to the right in labels. Inspect the selected predictions and explain why the model now learns the wrong association.
