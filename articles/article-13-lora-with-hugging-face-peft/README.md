# Part 13. Fine-Tuning an LLM Using Hugging Face PEFT and LoRA

PEFT adds LoRA modules to selected projections in a Hugging Face model. For a maintenance reply, you can train the answer while using the question as context.

Install dependencies with `python -m pip install -r requirements.txt`. Use the default local smoke test or pass a compatible GPT-2 checkpoint with --model. Run `python lesson.py`.

[Read Part 13](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-13-lora-with-hugging-face-peft/notebooks/lesson.ipynb)

## What to inspect

The lab defaults to a tiny local GPT-2 configuration for a CPU check. An optional model ID selects a compatible pretrained GPT-2 checkpoint for the same training path. The default run saves, reloads, and merges the adapter.

Try another module choice on a compatible GPT-2 checkpoint. Compare trainable counts and evaluate on reports you kept out of training.
