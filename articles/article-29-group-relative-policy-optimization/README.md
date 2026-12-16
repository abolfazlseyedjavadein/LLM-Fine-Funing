# Part 29. Group Relative Policy Optimization (GRPO)

GRPO asks a model for several answers to the same prompt and compares their rewards within that group. That lets it estimate relative advantage without a separate learned value model in the original formulation.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 29](https://codetipsacademy.com/Articles/Details/52) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-29-group-relative-policy-optimization/notebooks/lesson.ipynb)

## What to inspect

The lab grades four candidate answers to one arithmetic problem. It prints the normalized rewards and checks the all-equal case. This isolates advantage estimation before adding rollout infrastructure.

Try a group with one correct response out of eight. Compare its normalized advantage with a group that contains four correct responses.

## What if every answer is correct?

For “What is 3 + 5?” the answers 8, 7, eight and 8 get [1, 0, 1, 1] under a rule that accepts both spellings. The mean is 0.75. Subtract it to get [0.25, −0.75, 0.25, 0.25].

The population standard deviation is about 0.433. Divide each difference by it to get approximately [0.577, −1.732, 0.577, 0.577]. The lone mistake stands out. If everyone ties, the centered rewards are zero and adding a tiny denominator prevents division by zero.

Sample several answers for each prompt separately. Mixing easy and hard questions into the same group would change the comparison. When all answers tie there is no relative reward signal, although a separate KL penalty can still affect the update.


## Transformer experiment

Run `python transformer.py` after installing the requirements. Sample eight one-token replies per report and score each against its correct label. Keep the old scores fixed for two optimizer steps. The clipped gain limits the incentive to move too far. With only two choices we can compute the exact KL penalty by summing both terms. The final sampled reward is a noisy estimate, so check the unseen prompts separately.
