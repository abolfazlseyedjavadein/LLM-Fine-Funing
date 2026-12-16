# Part 20. Preparing High-Quality LLM Fine-Tuning Datasets

A training dataset is a specification by example. If three records describe the same incident, splitting those records across training and evaluation can make the model look better than it is.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 20](https://codetipsacademy.com/Articles/Details/43) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-20-prepare-fine-tuning-data/notebooks/lesson.ipynb)

## What to inspect

The lab validates sample records, normalizes exact duplicates, groups by incident, and creates a reproducible split. It prints JSONL that can be redirected to a file.

Add a paraphrase of an existing incident. Give it the same incident ID and confirm that it travels with the original.

## How can a test answer leak into training?

“The east exit is blocked” and “A trolley blocks the east exit” may describe one incident. Even if their text differs, putting one in training and the other in validation tests recognition of a familiar event. Give both the same incident ID before splitting.

Normalize whitespace and case to catch exact repeats. Stop when identical text has conflicting priorities. Then shuffle incident IDs once and select complete groups. The printed JSONL has one JSON object per line. Redirect it with python lesson.py > train.jsonl.

This tiny split reserves one incident for validation. For a real comparison, reserve another independent test set before tuning. Count labels and token lengths within each split. Review generated paraphrases alongside their originals and keep them in the same group.

