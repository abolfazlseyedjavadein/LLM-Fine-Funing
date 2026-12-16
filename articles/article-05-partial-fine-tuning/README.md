# Part 05. Partial Fine-Tuning and Layer Freezing

You can adapt an existing model while protecting some of its weights. Start here when a small dataset makes a full update expensive or hard to justify.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 05](https://codetipsacademy.com/Articles/Details/28) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-05-partial-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

This example runs one backward pass through a frozen middle layer. Before the step it records the middle weights. Afterward it checks that the first and last layers got gradients while the frozen layer stayed identical.

Freeze the first layer instead. Check which gradients disappear and which remain. Then compare a head-only checkpoint with a checkpoint that includes the full model.

## Can a frozen layer pass a gradient?

Imagine three volume controls in a row. Lock the middle one at a gain of three. Moving the first control by one unit still changes the output of the middle control by three. The locked setting matters even though you never turn it.

The first layer needs the derivative through the middle layer. Setting requires_grad to False on the middle weights leaves that path open. Detaching the middle output would cut the path. The earlier trainable layer would then have no way to learn from the final error.

Check two things separately. A missing gradient tells you the parameter received no derivative. Comparing a saved copy with the final tensor tells you whether its value actually changed. When experimenting with another freeze pattern, update the assertions to match it.

