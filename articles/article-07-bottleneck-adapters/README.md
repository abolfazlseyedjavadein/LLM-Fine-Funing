# Part 07. Bottleneck Adapters Explained from Scratch

A bottleneck adapter reads a large hidden vector, compresses it, transforms it, and expands it again. Adding that small correction to the original vector lets the surrounding model keep its existing shape.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 07](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-07-bottleneck-adapters/notebooks/lesson.ipynb)

## What to inspect

The lab starts with an identity adapter at width four. It trains the adapter to add a small change to two sample vectors and checks that the loss decreases.

Try a bottleneck of one and then three. Compare the training loss and parameter count. Try several input vectors before deciding that a larger bottleneck is worthwhile.
