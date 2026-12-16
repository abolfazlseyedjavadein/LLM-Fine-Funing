# Part 07. Bottleneck Adapters Explained from Scratch

A bottleneck adapter reads a large hidden vector, compresses it, transforms it, and expands it again. Adding that small correction to the original vector lets the surrounding model keep its existing shape.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 07](https://codetipsacademy.com/Articles/Details/30) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-07-bottleneck-adapters/notebooks/lesson.ipynb)

## What to inspect

The lab starts with an adapter that leaves the input unchanged at width four. It trains the adapter to add a small change to two sample vectors and checks that the loss decreases.

Try a bottleneck of one and then three. Compare the training loss and parameter count. Try several input vectors before deciding that a larger bottleneck is worthwhile.

## Why add the input back?

Suppose a layer already produces a useful four-number description. You want to nudge its first number up by 0.5 and its last down by 0.5. Asking a small network to predict just that change lets the original description travel around it untouched.

The down projection maps four values to two. A nonlinear activation lets the correction depend on the input. The up projection returns four values so addition makes sense. There are 8 weights and 2 biases on the way down, then 8 weights and 4 biases on the way up.

Check the initial equality before training. A zero output projection makes the correction zero. At that point the output projection can start learning, and once it changes, a gradient can reach the down projection too.

