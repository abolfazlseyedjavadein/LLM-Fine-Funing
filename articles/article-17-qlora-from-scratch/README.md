# Part 17. QLoRA Explained from Scratch

QLoRA keeps the base weights compressed and trains a small LoRA branch alongside them. The original weights do not need optimizer state.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 17](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-17-qlora-from-scratch/notebooks/lesson.ipynb)

## What to inspect

The lab sets integer codes and one scale as buffers, then fits an adapter on top of the reconstructed weights. An assertion checks that the stored codes remain exactly the same.

Compare the reconstructed base output with the original float output before adaptation. Which inputs make the quantization error visible?
