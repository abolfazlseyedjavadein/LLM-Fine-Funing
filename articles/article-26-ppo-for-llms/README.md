# Part 26. Proximal Policy Optimization (PPO) for LLMs

PPO updates a sampled policy using the change in probability of each sampled action. Clipping limits how much an example can reward an update once the probability ratio moves far enough.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 26](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-26-ppo-for-llms/notebooks/lesson.ipynb)

## What to inspect

The script prints the objective for positive and negative advantages at several ratios. It highlights why clipping the ratio alone would give a different rule for negative advantages.

At ratio 1.4 and advantage −2, calculate both products. Explain why the larger negative penalty remains active.
