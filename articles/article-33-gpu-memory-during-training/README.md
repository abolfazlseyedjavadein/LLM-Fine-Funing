# Part 33. Optimizing GPU Memory During Fine-Tuning

A model that fits for inference may run out of memory during training. Training adds gradients, optimizer state, saved activations, and temporary allocations.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 33](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-33-gpu-memory-during-training/notebooks/lesson.ipynb)

## What to inspect

The script estimates persistent storage from an explicit dtype assumption. It shows the difference between training all weights and training one percent. The result is a lower bound before activation and temporary memory.

Estimate storage with your proposed base and trainable counts. Then compare a profiler run at two microbatch sizes and record the actual peak.
