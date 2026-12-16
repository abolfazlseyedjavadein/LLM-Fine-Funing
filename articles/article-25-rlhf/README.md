# Part 25. Reinforcement Learning from Human Feedback (RLHF)

Reinforcement learning from human feedback (RLHF) uses human judgments to shape what a model generates. A common pipeline first teaches the model to follow instructions and then optimizes its responses against a learned reward.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 25](https://codetipsacademy.com/Articles/Details/48) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-25-rlhf/notebooks/lesson.ipynb)

## What to inspect

The lab solves a two-answer toy decision exactly. One response has a higher reward, but the KL term charges for moving away from the reference. Sweeping the penalty illustrates the trade-off before using PPO.

Swap the reference probabilities and rerun. Then change beta to see how quickly the optimized policy moves toward the higher-reward answer.

## How much should a reward change an answer?

An assistant initially chooses the useful response 30 times out of 100. A reviewer gives that response one point and the other zero. Maximizing the score alone would send every request to the first response the reviewer liked, even if the scoring rule were imperfect.

Here beta controls the cost of departing from the starting distribution. With beta 0.5, the useful response receives weight 0.3 × exp(2), about 2.22. The alternative keeps weight 0.7. Dividing by their sum gives about 0.76 for the useful response.

The reference stays fixed. KL divergence measures how far the new probability distribution moves from it. Compare the rows as beta grows. This exact two-choice solution helps you interpret the objective before introducing sampled updates.

