# Part 19. Comparing Full Fine-Tuning, LoRA, QLoRA and DoRA

Choosing between full tuning, LoRA, QLoRA, and DoRA takes two comparisons. Measure how well each model solves the task, then measure what it costs to train and serve.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 19](https://codetipsacademy.com/Articles/Details/42) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-19-compare-full-lora-qlora-dora/notebooks/lesson.ipynb)

## What to inspect

The calculator estimates storage for one projection. It prints lower bounds for the base and task parameters, without optimizer buffers or temporary memory.

Make a benchmark card for one maintenance dataset. Select a metric for urgent calls, one regression test, and one resource limit before training.

## What fits in eight mebibytes?

Multiply 4,096 by itself and you get 16,777,216 weights. At two bytes each that is 32 MiB. At four bits each, two weights fit in a byte, giving 8 MiB before scales. One MiB is 1,048,576 bytes.

The rank-eight adapter adds 65,536 two-byte values, or 0.125 MiB. That explains why LoRA uses slightly more total weight storage than a plain 16-bit base even though it trains far fewer values. The large training savings come from gradients and optimizer state.

Benchmark a fixed set of prompts before merging and after deployment. Record peak memory, tokens per second, missed urgent cases and accuracy on earlier tasks. A smaller checkpoint can still serve more slowly when its kernels spend time unpacking weights.

