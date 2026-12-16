# Part 13. Fine-Tuning an LLM Using Hugging Face PEFT and LoRA

PEFT adds LoRA modules to selected projections in a Hugging Face model. For a maintenance reply, you can train the answer while using the question as context.

Install dependencies with `python -m pip install -r requirements.txt`. Use the default local smoke test or pass a compatible GPT-2 checkpoint with --model. Run `python lesson.py`.

[Read Part 13](https://codetipsacademy.com/Articles/Details/36) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-13-lora-with-hugging-face-peft/notebooks/lesson.ipynb)

## What to inspect

The lab defaults to a tiny local GPT-2 configuration for a CPU check. An optional model ID selects a compatible pretrained GPT-2 checkpoint for the same training path. The default run saves, reloads, and merges the adapter.

Try another module choice on a compatible GPT-2 checkpoint. Compare trainable counts and evaluate on reports you kept out of training.

## Which tokens pay for a mistake?

In the offline example, [3, 4] represents the prompt and [5, 6] the completion. The input has all four IDs. The labels become [−100, −100, 5, 6]. GPT-2 shifts the labels internally so the output at 4 predicts 5 and the output at 5 predicts 6.

The PEFT wrapper puts a rank-four update on the combined attention projection called c_attn. At alpha eight, the usual multiplier is two. The untouched copy is essential because attaching the adapter changes the model object. Evaluation mode disables dropout for a fair comparison.

The default checkpoint starts randomly. To try pretrained weights, run python lesson.py --model distilgpt2 with network access. The temporary directory disappears at the end. Use a persistent directory if you intend to deploy the adapter. One example tests the mechanics only.

