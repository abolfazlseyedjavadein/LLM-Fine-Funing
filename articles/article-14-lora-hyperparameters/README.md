# Part 14. Understanding LoRA Hyperparameters

Rank controls the size of the low-rank update. Alpha, learning rate, and the choice of target layers affect how much that update changes the model.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 14](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-14-lora-hyperparameters/notebooks/lesson.ipynb)

## What to inspect

The calculator compares three ranks and computes optimizer steps for a dataset when incomplete batches count. Its parameter total covers each listed projection once.

Design a three-run experiment that changes rank at fixed scale and target modules. Decide what validation gain would justify the higher rank.
