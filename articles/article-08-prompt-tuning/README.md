# Part 08. Prompt Tuning and Soft Prompts

A written prompt feeds the tokenizer and becomes a sequence of IDs. A soft prompt is a short sequence of trainable vectors that the model receives directly before the ordinary token embeddings.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 08](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-08-prompt-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab prepends two vectors to a short input and trains only those vectors. A frozen attention layer lets the virtual tokens influence the score for the last real token.

Change the number of virtual tokens. Print the sequence shape and compare the learned prompts for two different labels.
