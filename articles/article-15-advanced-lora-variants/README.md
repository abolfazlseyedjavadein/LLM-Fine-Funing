# Part 15. Advanced LoRA Variants

Once plain LoRA works, you can ask whether another parameterization improves your actual bottleneck. A variant may change the scale, the rank distribution, the update geometry, or the number of learned values.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 15](https://codetipsacademy.com/Articles/Details/38) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-15-advanced-lora-variants/notebooks/lesson.ipynb)

## What to inspect

The lab illustrates standard and rank-stabilized scaling and builds a single DoRA-style column update. It verifies that normalization makes the resulting column length equal to the learned magnitude.

Try ranks 4 and 64 at fixed alpha. Compare the two scale formulas, then design a quality test before choosing one for a workload.

## What changes when a weight turns?

An arrow [3, 4] has length five. Add [0.2, −0.1] to get [3.2, 3.9]. Divide by its new length to keep just its direction, then multiply by six. That is why the final length check passes even though the direction changed.

DoRA separates direction and magnitude. Rank-stabilized LoRA changes a different choice. At rank 64 and alpha 16, ordinary scaling gives 0.25 and the square-root rule gives 2. A larger multiplier says nothing by itself about validation quality.

For a fixed budget, AdaLoRA reallocates capacity across matrices. VeRA shares frozen random factors and learns scales. LoHa combines updates by element-wise multiplication, LoKr uses a Kronecker product, and DyLoRA trains for a range of usable ranks. Compare against plain LoRA with the same held-out task and serving constraints.

