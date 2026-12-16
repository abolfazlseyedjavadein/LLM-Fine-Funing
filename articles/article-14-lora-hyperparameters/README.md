# Part 14. Understanding LoRA Hyperparameters

Rank controls the size of the low-rank update. Alpha, learning rate, and the choice of target layers affect how much that update changes the model.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 14](https://codetipsacademy.com/Articles/Details/37) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-14-lora-hyperparameters/notebooks/lesson.ipynb)

## What to inspect

The calculator compares three ranks and computes optimizer steps for a dataset when incomplete batches count. Its parameter total covers each listed projection once.

Design a three-run experiment that changes rank at fixed scale and target modules. Decide what validation gain would justify the higher rank.

## How do you compare ranks fairly?

Run A uses rank four and alpha eight. Run B uses rank eight and alpha sixteen. Both multiply the update by two. Holding alpha at eight instead would change the multiplier as well as capacity.

With 1,003 examples and eight per batch, 125 batches are full and one contains three examples. Accumulating gradients for four batches makes 31 full updates and one final partial update. That last update happens only if you flush the remainder.

Keep the same target layers, split, learning rate, dropout and token limit. Record the scored tokens and validation loss after each epoch. A shorter token limit might remove the reply altogether and make a comparison meaningless.

