# Part 25. Reinforcement Learning from Human Feedback (RLHF)

Reinforcement learning from human feedback (RLHF) uses human judgments to shape what a model generates. A common pipeline first teaches the model to follow instructions and then optimizes its responses against a learned reward.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 25](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-25-rlhf/notebooks/lesson.ipynb)

## What to inspect

The lab solves a two-answer toy decision exactly. One response has a higher reward, but the KL term charges for moving away from the reference. Sweeping the penalty illustrates the trade-off before using PPO.

Swap the reference probabilities and rerun. Then change beta to see how quickly the optimized policy moves toward the higher-reward answer.
