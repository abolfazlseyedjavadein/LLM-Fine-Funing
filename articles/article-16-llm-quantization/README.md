# Part 16. Quantization for Large Language Models

Quantization stores a weight using fewer bits. A group of weights shares the information needed to reconstruct an approximation, usually a scale and sometimes a zero point.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 16](https://codetipsacademy.com/Articles/Details/39) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-16-llm-quantization/notebooks/lesson.ipynb)

## What to inspect

The lab quantizes [−0.52, −0.08, 0.14, 0.69] as one block. It prints each code, reconstructed value, and absolute error. It also checks the all-zero case.

Add an outlier of 5.0. Compare the errors on the original four weights before and after splitting the outlier into a separate block.

## Where does rounding lose information?

A four-bit code has sixteen possible patterns. Our symmetric example uses fifteen levels, from −7 through 7, with zero at the center. The largest magnitude is 0.69, so one step is 0.69 / 7, about 0.0986.

Divide 0.14 by the step size. The result is about 1.42, which rounds to code 1. Multiply by the step size to get 0.0986 back. The missing 0.0414 is quantization error. An all-zero block needs a special case to avoid division by zero.

Add a weight of 5.0 and the step grows to about 0.714. Now 0.14 rounds to zero. Smaller blocks can isolate that outlier, but each block needs its own scale. NF4 instead uses nonuniform levels designed around normally distributed weights.

