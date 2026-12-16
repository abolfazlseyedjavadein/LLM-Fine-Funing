# Part 27. Direct Preference Optimization (DPO)

Direct Preference Optimization (DPO) trains from a chosen and a rejected response. It looks at how the trainable policy changes their relative probabilities compared with a reference.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 27](https://codetipsacademy.com/Articles/Details/50) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-27-direct-preference-optimization/notebooks/lesson.ipynb)

## What to inspect

The lab trains a small categorical policy on one preferred response pair. It shows a zero-margin loss of log(2), then checks that the preferred margin grows.

Change beta and compare the initial gradient magnitude. Design a held-out pair that reverses a style cue such as answer length.

## How does a pair turn into a loss?

A reviewer prefers “I’ve opened a ticket” to “I see.” At first both the reference and the trainable model give the replies equal odds. The change in log odds is zero, so the pair loss is log(2), about 0.693.

Now suppose the new odds are three to one and the reference still has equal odds. The margin is log(3), about 1.099. With beta 0.2 the loss becomes log(1 + exp(−0.2 × 1.099)), about 0.589. The decrease tells you the comparison moved in the desired direction.

For multi-token replies, add the log probabilities of the reply tokens conditioned on their prefixes. Exclude the prompt from both sums. The Transformer exercise uses one token per candidate so you can see exactly which two scores enter each comparison.


## Transformer experiment

Run `python transformer.py` after installing the requirements. Freeze the reference scores with detach. Each row represents one report. Reading the diagonal selects urgent for the first row and routine for the second. Subtract the opposite choices, apply the pair loss and update only the LoRA factors. The pair loss fell from 0.693 to 0.648. Check the separate predictions below.
