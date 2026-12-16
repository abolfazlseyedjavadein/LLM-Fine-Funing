# Part 18. Practical QLoRA Fine-Tuning

Load the base model in 4-bit NF4, prepare it for adapter training, and train LoRA on a small labeled example.

Install dependencies with `python -m pip install -r requirements.txt`. The default training mode requires an NVIDIA GPU and downloads the named base checkpoint. The dry run runs on CPU. Run `python lesson.py --dry-run`.

[Read Part 18](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-18-practical-qlora/notebooks/lesson.ipynb)

## What to inspect

The full script supports a dry run on CPU and a training run on Colab with a supported GPU. The notebook runs the training branch. It saves the adapter and tokenizer into the working directory.

On a GPU, add a separate held-out report with different wording. Compare the probability of the expected completion before and after training.
