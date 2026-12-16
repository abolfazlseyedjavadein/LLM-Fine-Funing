# Part 09. Prefix Tuning

Prefix tuning adds trainable keys and values to attention. Real tokens can use the prefix while keeping their own queries.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 09](https://codetipsacademy.com/Articles/Details/32) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-09-prefix-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab makes a one-query attention calculation and learns two prefix key/value rows. The real key and value stay fixed. The output moves toward a desired vector.

Print the learned attention weights. Try freezing the prefix keys while still training the values, and compare the result.

## Which part decides where to look?

Think of a key as an index entry and its value as the information stored there. A query compares itself with the keys. A close match gives the corresponding value a larger share of the result.

Here the query [1, 0] picks out the first coordinate of each key. Divide those scores by the square root of two and apply softmax to obtain three nonnegative shares that sum to one. If all three keys tie, each value contributes one third.

The two prefix rows can learn both how much attention to attract and what information to supply. A soft prompt starts at the input. A prefix can provide keys and values directly inside multiple attention layers.

