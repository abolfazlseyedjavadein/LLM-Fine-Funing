# Part 21. Chat Templates, Tokenization and Loss Masking

A chat model receives one token sequence. A chat template shows it where the user message ends and the assistant response begins. A loss mask then decides which tokens the optimizer should score.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 21](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-21-chat-templates-and-loss-masking/notebooks/lesson.ipynb)

## What to inspect

Use three tiny segments: a user message, an assistant role marker, and the reply. The script prints which positions supply context and which are scored.

Add one extra assistant word. Predict how many supervised tokens remain if the sequence is truncated just before the end marker.
