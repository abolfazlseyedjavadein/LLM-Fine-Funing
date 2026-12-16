# Part 30. RLVR, RLAIF and Reasoning Model Training

The reward source changes what a model learns. For a verifiable task, you can often check the final answer directly. For a subjective task, an AI judge can provide feedback under a written rubric.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 30](https://codetipsacademy.com/Articles/Details/53) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-30-rlvr-rlaif-and-reasoning/notebooks/lesson.ipynb)

## What to inspect

The lab grades a final integer using a small explicit format. It compares the result with a tempting substring shortcut and checks that equivalent accepted formats receive credit.

Add a valid negative result and an invalid decimal. Describe whether both should be accepted under your rubric before editing the pattern.

## Would your grader give 18 credit for 8?

A substring check would. Start with a contract. Accept a signed whole number with optional surrounding spaces and an optional “Answer:” prefix. Require the entire response to match. Under that contract “eight” fails even though the previous exercise accepted it.

The regular expression first checks the shape of the response. The captured digits are then converted to an integer and compared with the expected value. This separates parsing from correctness. A well-formed 18 is still wrong.

A correct final integer gives no evidence that the explanation is valid. For explanations, give a judge a rubric, sample disagreements for human review and swap answer order to test for bias. Keep the format score separate so a formatting failure is visible.

