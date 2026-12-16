# Part 34. Deploying Fine-Tuned LLMs

A model is ready for serving when you can identify the exact base, adapter, tokenizer, and prompt format that produced the tested result.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 34](https://codetipsacademy.com/Articles/Details/57) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-34-deploy-fine-tuned-llms/notebooks/lesson.ipynb)

## What to inspect

The lab starts an HTTP server on loopback and checks a real request automatically. Run with the serve option to keep the service running locally.

Add an invalid JSON request and a report that exceeds the limit. Assert that the server responds with a client error in both cases.

## How do you know the right model answered?

Send one request with the report “The exit is blocked.” Expect both a priority and a model version. Without the version, two servers running different adapters can return plausible answers and leave you guessing which one handled the request.

The default run opens an available local port, sends JSON, checks both fields, then shuts down. Its predictor is deliberately a keyword rule. Try “The exit is no longer blocked.” The service can pass every transport check while the rule gets that report wrong.

Replace the rule with the restored predictor in the next lesson. Record the base revision, adapter, vocabulary and template together. Log latency and error rates by model version. For a rollout, keep the previous version available and test the rollback on a known request.

