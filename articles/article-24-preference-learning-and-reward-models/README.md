# Part 24. Understanding Preference Learning and Reward Models

A preference dataset says which answer a reviewer liked better. A reward model learns to give the preferred answer a higher score under that review policy.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 24](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-24-preference-learning-and-reward-models/notebooks/lesson.ipynb)

## What to inspect

The lab learns a linear score on two toy features. One feature measures whether a reply includes a needed action. The other is response length. Pairs contain competing length examples to reduce the shortcut.

Remove the examples where the shorter response wins. Test whether the reward starts favoring long answers even when they omit the action.
