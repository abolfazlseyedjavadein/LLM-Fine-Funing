# Part 09. Prefix Tuning

Prefix tuning adds trainable keys and values to attention. Real tokens can use the prefix while keeping their own queries.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 09](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-09-prefix-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab makes a one-query attention calculation and learns two prefix key/value rows. The real key and value stay fixed. The output moves toward a desired vector.

Print the learned attention weights. Try freezing the prefix keys while still training the values, and compare the result.
