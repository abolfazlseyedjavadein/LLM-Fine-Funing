# Part 04. Full Fine-Tuning of Large Language Models

Suppose a desk assistant already knows how to predict words in a maintenance note. You now want it to turn a note into a priority label. Full fine-tuning starts from its existing weights and lets the optimizer change every trainable layer.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 04](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-04-full-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab first trains a tiny recurrent language model on short sentences, then saves that starting state and adapts every layer. It trains on a new pattern where a blocked exit is urgent. The small vocabulary makes the training loop easy to trace.

Try changing the adaptation learning rate. Compare the loss on the new examples and the original examples. A gain on the new task and a regression on the earlier task is a sign to adjust the training recipe.
