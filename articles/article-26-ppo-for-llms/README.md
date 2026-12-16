# Part 26. Proximal Policy Optimization (PPO) for LLMs

PPO updates a sampled policy using the change in probability of each sampled action. Clipping limits how much an example can reward an update once the probability ratio moves far enough.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 26](https://codetipsacademy.com/Articles/Details/49) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-26-ppo-for-llms/notebooks/lesson.ipynb)

## What to inspect

The script prints the objective for positive and negative advantages at several ratios. It highlights why clipping the ratio alone would give a different rule for negative advantages.

At ratio 1.4 and advantage −2, calculate both products. Explain why the larger negative penalty remains active.

## Why does the sign matter in PPO?

Suppose the previous policy chose a word with probability 0.20 and the new one gives it 0.28. The ratio is 1.4. An advantage of +2 means the sampled outcome was two units better than the baseline expected.

With a 20% clip, compare 1.4 × 2 = 2.8 with 1.2 × 2 = 2.4. PPO keeps the smaller value, so increasing the probability further earns no extra credit. With advantage −2 the candidates become −2.8 and −2.4. Keeping −2.8 still penalizes the bad move.

The script returns the quantity to maximize. A minimization optimizer would use its negative. Keep the old sampling policy fixed during these updates. A separate reference model can penalize long-term drift. Those two comparisons serve different purposes.

