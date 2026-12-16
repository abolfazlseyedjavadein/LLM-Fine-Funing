# Part 30. RLVR, RLAIF and Reasoning Model Training

The reward source changes what a model learns. For a verifiable task, you can often check the final answer directly. For a subjective task, an AI judge can provide feedback under a written rubric.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 30](https://codetipsacademy.com/Articles/Series/fine-tuning-methods) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-30-rlvr-rlaif-and-reasoning/notebooks/lesson.ipynb)

## What to inspect

The lab grades a final integer using a small explicit format. It compares the result with a tempting substring shortcut and checks that equivalent accepted formats receive credit.

Add a valid negative result and an invalid decimal. Describe whether both should be accepted under your rubric before editing the pattern.
