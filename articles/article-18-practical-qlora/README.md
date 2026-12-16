# Part 18. Practical QLoRA Fine-Tuning

Load the base model in 4-bit NF4, prepare it for adapter training, and train LoRA on two labeled reports.

Install dependencies with `python -m pip install -r requirements.txt`. The default training mode requires an NVIDIA GPU and downloads the named base checkpoint. Use the CPU option to preview the configuration. Run `python lesson.py --dry-run`.

[Read Part 18](https://codetipsacademy.com/Articles/Details/41) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-18-practical-qlora/notebooks/lesson.ipynb)

## What to inspect

The full script supports a dry run on CPU and a training run on Colab with a supported NVIDIA GPU. The notebook runs the training branch. It saves the adapter and tokenizer into the working directory.

On a GPU, replace the held-out report with a routine case. Compare the probability of the expected completion before and after training.

## How do you tell whether the adapter helped?

Train on a blocked fire exit and a slow clock. Keep “A cabinet is blocking the emergency exit” aside. Before and after training, score both possible labels for that new report. A smaller average token loss means the model gave the label more probability per token.

The base is stored in NF4. The compute type controls arithmetic after reconstruction. Preparing the model freezes the base. LoRA adds trainable paths to the query and value projections. The prompt stays visible, but only the answer contributes to loss.

Compare the printed continuation with the two candidate losses. A model can prefer urgent over routine yet generate an explanation instead. The eight updates and one held-out prompt are a wiring check. Include routine cases and unfamiliar wording before drawing conclusions.

