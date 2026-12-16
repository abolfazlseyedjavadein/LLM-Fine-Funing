# Part 35. Complete End-to-End LLM Fine-Tuning Project

The maintenance desk wants a consistent urgent or routine label. Build the whole workflow on a small example so every decision can be inspected before replacing it with a real checkpoint and dataset.

Install dependencies with `python -m pip install -r requirements.txt`. Run the script to train and save an artifact. Then run it with --serve or use the supplied Dockerfile. Run `python lesson.py`.

[Read Part 35](https://codetipsacademy.com/Articles/Details/58) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-35-end-to-end-fine-tuning-project/notebooks/lesson.ipynb)

## What to inspect

Run the project on CPU. It prints the baseline and selected validation rate, saves the adaptation, reloads it, and prints the test result. An optional API flag exposes the saved model locally.

Add scenarios that use different wording from training. Look at urgent recall before asking for a larger model. Use the Dockerfile if you want to test the packaged runtime.

## Can you reproduce a prediction after restarting?

Imagine the service is restarted overnight. If the word “blocked” used to occupy column three and now occupies column five, loading the same weights can silently change the answer. Save the vocabulary in its original order with the weights.

The first program turns a report into one presence flag per word. It freezes a linear classifier, trains two adapter candidates and selects the lower validation loss. The saved version and vocabulary are checked on reload. Only then does the script evaluate the test cases.

Word presence ignores order and often misses negation. Compare “The exit is blocked” with “The exit is no longer blocked.” The Transformer exercise below can represent order, but it still needs contrastive examples to learn this distinction. Neither small dataset is suitable for live incident routing.


## Transformer experiment

Run `python transformer.py` after installing the requirements. Train two LoRA adapters from identical starting weights. Select the lower validation loss, save the base, adapter and word list, then reload them and compare scores. The selected rate was 0.002. Our model predicted urgent twice, missing the routine case. Keep the baseline until you have more independent reports. The priority folder printed below belongs to this experiment. The optional HTTP server uses the first program’s classifier.
