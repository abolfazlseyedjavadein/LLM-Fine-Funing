# Part 29. Group Relative Policy Optimization (GRPO)

GRPO asks a model for several answers to the same prompt and compares their rewards within that group. That lets it estimate relative advantage without a separate learned value model in the original formulation.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 29](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-29-group-relative-policy-optimization/notebooks/lesson.ipynb)

## What to inspect

The lab grades four candidate answers to one arithmetic problem. It prints the normalized rewards and checks the all-equal case. This isolates advantage estimation before adding rollout infrastructure.

Try a group with one correct response out of eight. Compare its normalized advantage with a group that contains four correct responses.
