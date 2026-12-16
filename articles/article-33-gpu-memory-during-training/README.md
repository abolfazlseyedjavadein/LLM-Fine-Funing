# Part 33. Optimizing GPU Memory During Fine-Tuning

A model that fits for inference may run out of memory during training. Training adds gradients, optimizer state, saved activations, and temporary allocations.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 33](https://codetipsacademy.com/Articles/Details/56) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-33-gpu-memory-during-training/notebooks/lesson.ipynb)

## What to inspect

The script estimates persistent storage from an explicit dtype assumption. It shows the difference between training all weights and training one percent. The result is a lower bound before activation and temporary memory.

Estimate storage with your proposed base and trainable counts. Then compare a profiler run at two microbatch sizes and record the actual peak.

## Why does the first optimizer step run out of memory?

One billion two-byte weights occupy two billion bytes. Add two bytes per gradient and eight for two floating-point Adam histories. That is twelve billion bytes, about 11.18 GiB, before storing intermediate activations.

If only one percent of those weights trains, all two billion weight bytes remain. The extra ten bytes now apply to ten million values. The total is 2.1 billion bytes, about 1.96 GiB. A separate full-precision master copy would add another four bytes per trainable value.

If longer sequences trigger the failure, reduce the microbatch or checkpoint activations and recompute them during backpropagation. Accumulate smaller batches to keep the effective batch size. If persistent state dominates, consider sharding it across devices with ZeRO or FSDP.

