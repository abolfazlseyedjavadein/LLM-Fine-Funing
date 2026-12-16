# Part 35. Complete End-to-End LLM Fine-Tuning Project

The maintenance desk wants a consistent urgent or routine label. Build the whole workflow on a small example so every decision can be inspected before replacing it with a real checkpoint and dataset.

Install dependencies with `python -m pip install -r requirements.txt`. Run the script to train and save an artifact. Then run it with --serve or use the supplied Dockerfile. Run `python lesson.py`.

[Read Part 35](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-35-end-to-end-fine-tuning-project/notebooks/lesson.ipynb)

## What to inspect

Run the project on CPU. It prints the baseline and selected validation rate, saves the adaptation, reloads it, and prints the test result. An optional API flag exposes the saved model locally.

Add scenarios that use different wording from training. Look at urgent recall before asking for a larger model. Use the Dockerfile if you want to test the packaged runtime.
