# Part 19. Comparing Full Fine-Tuning, LoRA, QLoRA and DoRA

Choosing between full tuning, LoRA, QLoRA, and DoRA takes two comparisons. Measure how well each model solves the task, then measure what it costs to train and serve.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 19](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-19-compare-full-lora-qlora-dora/notebooks/lesson.ipynb)

## What to inspect

The calculator estimates storage for one projection. It prints lower bounds for the base and task parameters, without optimizer buffers or temporary memory.

Make a benchmark card for one maintenance dataset. Select a metric for urgent calls, one regression test, and one resource limit before training.
