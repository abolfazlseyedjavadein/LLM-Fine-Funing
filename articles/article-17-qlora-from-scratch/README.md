# Part 17. QLoRA Explained from Scratch

QLoRA keeps the base weights compressed and trains a small LoRA branch alongside them. The original weights do not need optimizer state.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 17](https://codetipsacademy.com/Articles/Details/40) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-17-qlora-from-scratch/notebooks/lesson.ipynb)

## What to inspect

The lab sets integer codes and one scale as buffers, then fits an adapter on top of the reconstructed weights. An assertion checks that the stored codes remain exactly the same.

Compare the reconstructed base output with the original float output before adaptation. Which inputs make the quantization error visible?

## How does a frozen integer weight learn?

It stays fixed. Imagine the original weight was 0.52 and reconstruction gives 0.50. At input 3 the frozen branch returns 1.50. A parallel correction of 0.06 would bring the output to 1.56 without touching the stored code.

Buffers travel with the model when you save it or move it between devices. The optimizer sees the adapter parameters. In the forward pass, reconstruct the base weight, compute the base result and add the adapter result. In the backward pass, the task error trains the adapter.

This CPU example stores integer codes in ordinary tensors. It demonstrates the two paths and cannot measure packed four-bit memory. Real QLoRA can also compress the scales themselves and use paged optimizer state to manage memory spikes.

