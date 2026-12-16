# Part 21. Chat Templates, Tokenization and Loss Masking

A chat model receives one token sequence. A chat template shows it where the user message ends and the assistant response begins. A loss mask then decides which tokens the optimizer should score.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 21](https://codetipsacademy.com/Articles/Details/44) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-21-chat-templates-and-loss-masking/notebooks/lesson.ipynb)

## What to inspect

Use three tiny segments: a user message, an assistant role marker, and the reply. The script prints which positions supply context and which are scored.

Add one extra assistant word. Predict how many supervised tokens remain if the sequence is truncated just before the end marker.

## Why can the model see an ignored word?

Imagine a teacher reading the question aloud and grading only the answer. The question stays available. That is why a user token can have attention mask 1 and label −100. The first says it is visible to later tokens. The second excludes it as a target.

Trace the assistant marker in the printed pairs. Its next target is urgent. The input urgent then predicts the end marker. Training with the correct earlier word supplied is called teacher forcing. At generation time the model has to use its own earlier prediction.

A template serializes roles into the exact markers expected by the checkpoint. When generating, add the assistant opening if the template requires it. For training, include the answer and check the final sequence after truncation. If every label is −100, discard or repair the row.

