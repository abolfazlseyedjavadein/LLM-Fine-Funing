# Part 08. Prompt Tuning and Soft Prompts

A written prompt feeds the tokenizer and becomes a sequence of IDs. A soft prompt is a short sequence of trainable vectors that the model receives directly before the ordinary token embeddings.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 08](https://codetipsacademy.com/Articles/Details/31) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-08-prompt-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab prepends two vectors to a short input and trains only those vectors. A frozen attention layer lets the virtual tokens influence the score for the last real token.

Change the number of virtual tokens. Print the sequence shape and compare the learned prompts for two different labels.

## Where do virtual tokens go?

Picture three words, each represented by four numbers. Add two learnable rows above them. You now have five positions, each still four numbers wide. Only eight new numbers belong to the prompt.

The first dimension counts examples. Expanding shares one prompt across them. Concatenating on dimension one extends the sequence. The last real token supplies the query, so it can gather information from the two new rows as well as the original three.

A written instruction can be read and edited. These eight numbers are learned by backpropagation. You must save them with the identity of the base model. Changing the embedding width would make the saved rows incompatible.

