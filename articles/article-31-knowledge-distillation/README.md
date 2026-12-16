# Part 31. Knowledge Distillation for LLMs

Distillation teaches a smaller student to imitate a teacher. A teacher’s probability distribution gives the student more information than the winning class alone.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 31](https://codetipsacademy.com/Articles/Details/54) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-31-knowledge-distillation/notebooks/lesson.ipynb)

## What to inspect

The lab fits a student on a single teacher distribution using both soft targets and a known class. It checks that the student gets closer in KL divergence.

Change the temperature to one and compare the learned probabilities. Try a case where the teacher preferred class disagrees with the verified label.

## What does the second choice teach?

A hard label says the first option won. A teacher assigning probabilities [0.60, 0.39, 0.01] also tells you the second answer was plausible. A teacher assigning [0.60, 0.01, 0.39] would give the same hard label but a different lesson.

The code starts from scores, also called logits. Dividing them by temperature two narrows the gaps before softmax. Both teacher and student use that temperature. The KL calculation receives student log probabilities and teacher probabilities in that order.

The printed distributions use ordinary temperature one. The hard-label term can push the student toward the correct class even more strongly than the teacher. When teacher and student vocabularies differ, another option is to train on complete teacher-generated responses.

