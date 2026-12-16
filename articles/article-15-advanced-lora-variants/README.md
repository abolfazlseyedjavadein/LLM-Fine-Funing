# Part 15. Advanced LoRA Variants

Once plain LoRA works, you can ask whether another parameterization improves your actual bottleneck. A variant may change the scale, the rank distribution, the update geometry, or the number of learned values.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 15](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-15-advanced-lora-variants/notebooks/lesson.ipynb)

## What to inspect

The lab illustrates standard and rank-stabilized scaling and builds a single DoRA-style column update. It verifies that normalization makes the resulting column length equal to the learned magnitude.

Try ranks 4 and 64 at fixed alpha. Compare the two scale formulas, then design a quality test before choosing one for a workload.
