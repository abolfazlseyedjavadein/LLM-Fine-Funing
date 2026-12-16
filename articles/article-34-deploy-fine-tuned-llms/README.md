# Part 34. Deploying Fine-Tuned LLMs

A model is ready for serving when you can identify the exact base, adapter, tokenizer, and prompt format that produced the tested result.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 34](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-34-deploy-fine-tuned-llms/notebooks/lesson.ipynb)

## What to inspect

The lab starts an HTTP server on loopback and checks a real request automatically. Run with the serve option to keep the service running locally.

Add an invalid JSON request and a report that exceeds the limit. Assert that the server responds with a client error in both cases.
