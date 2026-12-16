# Part 32. Evaluating Fine-Tuned LLMs

Evaluation asks whether a trained model does the job you care about. For a maintenance team, an aggregate score can hide missed urgent reports.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 32](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-32-evaluate-fine-tuned-llms/notebooks/lesson.ipynb)

## What to inspect

The lab computes confusion counts, precision, recall and F1 for base and tuned predictions. Seeing both false positives and false negatives tells you what changed.

Give the base and tuned models equal F1 but different recall. Explain which model you would choose under a requirement that urgent misses be rare.
