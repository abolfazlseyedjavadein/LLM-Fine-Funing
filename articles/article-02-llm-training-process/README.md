# One next-token training step

This CPU-only example uses Python 3.10 or later and the standard library. All three tokens, the embedding row, the initial output matrix, and the target appear in the script. No package installation, dataset preparation, or model download is needed.

Run `python examples/numerical_example.py` from this directory. The script prints cross-entropy and token probabilities before and after the update, then confirms that finite differences agree with eight analytic gradients. Edit `target` or `rate` in `main` to explore a different target or step size. The loss reduction assertion is expected to hold for the default configuration.

This is a three-token, two-feature model with an embedding and a vocabulary projection. Its purpose is to isolate the next-token objective and optimizer step. It omits attention blocks and takes no random samples.

[Run the same example in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-02-llm-training-process/notebooks/training_step.ipynb).
