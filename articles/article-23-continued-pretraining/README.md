# Part 23. Continued Pretraining and Domain Adaptation

Continued pretraining adapts a model to the language of a domain. A maintenance manual can supply useful terminology even when it contains no prompt-and-answer pairs.

Uses only the Python standard library. Run `python lesson.py`.

[Read Part 23](https://codetipsacademy.com/Articles/Details/46) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-23-continued-pretraining/notebooks/lesson.ipynb)

## What to inspect

The lab learns smoothed next-word counts on general text, then adds a small set of maintenance sentences. It compares probabilities while leaving one maintenance sentence outside both training sets.

Add several general sentences to the adaptation mix. Compare how often the domain phrase wins against a general phrase.

## Why can a new phrase get less likely?

“Workers inspect doors” contains two transitions. Adding manuals that say “workers inspect vents” helps the first transition. It can hurt the second because vents is now competing with doors after inspect.

Count how often each word follows its predecessor. Add one to every candidate count, including unseen candidates, then divide by the new total. This smoothing keeps probabilities positive. Average the negative logarithms for the two transitions and compare the result before and after adding manuals.

Domain-adaptive training uses documents from a field. Task-adaptive training narrows the documents to the target task. Neither requires labeled replies. If you also need a specific response format, follow the text phase with reviewed prompt and answer pairs.


## Transformer experiment

Run `python transformer.py` after installing the requirements. Compare the two lines printed by report before and after training on domain text. The loss on the new training sentences fell from 1.89 to 0.69, while loss on unseen combinations rose from 0.65 to 1.54. The model learned these two phrases too narrowly. Try mixing the general sentences back in.
