# Part 11. LoRA Explained from First Principles

LoRA adapts a weight matrix by learning a small correction. For one projection, you can calculate the correction on paper and see why it needs fewer numbers.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 11](https://codetipsacademy.com/Articles/Details/34) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-11-lora-from-first-principles/notebooks/lesson.ipynb)

## What to inspect

The lab uses input [2, 1], A = [1, −1], and B = [2, 1] transposed. A compresses the input to 1. B expands this to [2, 1]. With scaling 0.5 and identity base weights, the adapted output is [3, 1.5].

Change the input to [1, 1] and predict the result of the low-rank branch.

## What does rank one actually restrict?

Draw an arrow from the origin to [2, 1]. Every correction in this example lies on the line through that arrow. The input determines how far to move and in which direction. That single independent direction is what rank one means here.

For an input x, A picks a coordinate and B turns it into a correction. With the usual scale s = alpha / rank, the output is W x + s B(A x). The equivalent weight change is s B A. For this example its rows are [1, −1] and [0.5, −0.5]. The second row is half the first.

If x is [1, 1], A returns zero. The base still returns [1, 1]. Change the expected result in the assertion to test it. This two-by-two example saves no parameters. With 4,096 inputs and outputs, rank one uses 8,192 weights for the correction instead of 16,777,216.

