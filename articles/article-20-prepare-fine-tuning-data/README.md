# Part 20. Preparing High-Quality LLM Fine-Tuning Datasets

A training dataset is a specification by example. If three records describe the same incident, splitting those records across training and evaluation can make the model look better than it is.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 20](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-20-prepare-fine-tuning-data/notebooks/lesson.ipynb)

## What to inspect

The lab validates sample records, normalizes exact duplicates, groups by incident, and creates a reproducible split. It prints JSONL that can be redirected to a file.

Add a paraphrase of an existing incident. Give it the same incident ID and confirm that it travels with the original.
