# Part 10. IA³ — Activation-Based Parameter-Efficient Fine-Tuning

An activation scaling vector can turn features up or down. IA³ learns these multipliers while the base model’s weights stay fixed.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 10](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-10-ia3/notebooks/lesson.ipynb)

## What to inspect

The lab fits two scales to two features. Its target doubles the first feature and halves the second. Because both features are present in the input, the learned values can be checked directly.

Set the second input column to zero and retrain. Check which scale now has no useful training signal.
