# Part 31. Knowledge Distillation for LLMs

Distillation teaches a smaller student to imitate a teacher. A teacher’s probability distribution gives the student more information than the winning class alone.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 31](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-31-knowledge-distillation/notebooks/lesson.ipynb)

## What to inspect

The lab fits a student on a single teacher distribution using both soft targets and a known class. It checks that the student gets closer in KL divergence.

Change the temperature to one and compare the learned probabilities. Try a case where the teacher preferred class disagrees with the verified label.
