# Part 36. Choosing the Best LLM Fine-Tuning Method

Start with the behavior that is missing. A good method is one you can train, evaluate, and serve inside the constraints of the product.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 36](https://codetipsacademy.com/Articles/Details/59) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-36-choose-fine-tuning-method/notebooks/lesson.ipynb)

## What to inspect

The small decision helper turns three product questions into candidate experiments. Its branches are explicit so you can revise the policy before using it with your team.

Describe a task with changing company policy and an inconsistent response format. Design an experiment that isolates the benefit of retrieval from the benefit of SFT.

## Which experiment should you run on Monday?

Suppose an assistant quotes last month’s policy and sometimes omits the ticket number. These are two separate failures. Retrieve the current policy and check the answer against it. Then measure how often the ticket number is present with the correct policy already supplied.

If the format still fails, collect reviewed replies and try supervised tuning. If reviewers can consistently choose between two plausible replies, compare a subsequent preference stage. Choose a smaller adapter or quantized base only after estimating memory.

Write down a stopping rule before training. For example, compare the number of missing ticket numbers on the same held-out cases and reject any run that introduces a wrong policy quotation. The helper proposes the first experiment. Revisit the remaining failure after measuring it.

