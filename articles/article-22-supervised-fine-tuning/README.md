# Part 22. Supervised Fine-Tuning (SFT)

Supervised fine-tuning, or SFT, teaches a model from examples of the answers you want. The training signal is the target answer token at each scored position.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 22](https://codetipsacademy.com/Articles/Details/45) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-22-supervised-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab trains a tiny bigram model with a manual masked objective. It prints the change in loss and the most likely token after the assistant marker.

Move the first reply one token to the right in labels. Inspect the selected predictions and explain why the model now learns the wrong association.

## Why shift the answers left by one?

Read the first row as context, assistant marker, reply, end. Its IDs are [1, 2, 4, 5]. When the model has seen 2, it should predict 4. At 4 it should predict 5. The label for the marker itself is ignored.

The embedding here doubles as a table of next-token scores. Each row has six entries. Both examples share marker 2, so the table learns the same reply even though the earlier context differs. This is a bigram model. It sees just the immediately preceding token.

The second program keeps the entire prefix available through attention. Its GPT-2 model shifts labels internally. If you reuse the manual shift there, you accidentally train it to look two tokens ahead. Check a single row before starting a large job.


## Transformer experiment

Run `python transformer.py` after installing the requirements. Look for targets[:, :-1] = -100 inside fit. Only the final label counts. The model sees the complete prompt when predicting it. In this run the predictions switched from two routine labels to two urgent labels. Try adding a blocked printer and a slow door to break the association between the object and its label.
