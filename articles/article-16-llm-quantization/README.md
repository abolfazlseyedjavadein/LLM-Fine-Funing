# Part 16. Quantization for Large Language Models

Quantization stores a weight using fewer bits. A group of weights shares the information needed to reconstruct an approximation, usually a scale and sometimes a zero point.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 16](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-16-llm-quantization/notebooks/lesson.ipynb)

## What to inspect

The lab quantizes [−0.52, −0.08, 0.14, 0.69] as one block. It prints each code, reconstructed value, and absolute error. It also checks the all-zero case.

Add an outlier of 5.0. Compare the errors on the original four weights before and after splitting the outlier into a separate block.
