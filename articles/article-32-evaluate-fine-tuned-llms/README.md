# Part 32. Evaluating Fine-Tuned LLMs

Evaluation asks whether a trained model does the job you care about. For a maintenance team, an aggregate score can hide missed urgent reports.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 32](https://codetipsacademy.com/Articles/Details/55) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-32-evaluate-fine-tuned-llms/notebooks/lesson.ipynb)

## What to inspect

The lab computes confusion counts, precision, recall and F1 for base and tuned predictions. Seeing both false positives and false negatives tells you what changed.

Give the base and tuned models equal F1 but different recall. Explain which model you would choose under a requirement that urgent misses be rare.

## What did the new model actually fix?

Read the six rows as a queue of tickets. Three are urgent. The original model catches one, misses two and raises one false alarm. The tuned model catches all three but still raises the same false alarm.

Precision asks how many alerts were justified. Three out of four gives 75%. Recall asks how many urgent cases were caught. Three out of three gives 100%. Their harmonic mean, F1, is about 0.857. Keep the counts alongside the percentages.

For generated replies, separately check format, factual support and helpfulness. Score exact labels automatically and have reviewers inspect ambiguous answers without model names. Repeat an older task to detect forgetting. A six-ticket example explains the arithmetic and cannot establish reliability.

