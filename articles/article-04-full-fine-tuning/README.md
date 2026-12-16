# Part 04. Full Fine-Tuning of Large Language Models

Can a model that finishes sentences also learn to assign priorities to reports? Full fine-tuning starts from its existing weights and lets the optimizer change every trainable layer.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 04](https://codetipsacademy.com/Articles/Details/27) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-04-full-fine-tuning/notebooks/lesson.ipynb)

## What to inspect

The lab first trains a tiny recurrent language model on short sentences, then saves that starting state and adapts every layer. It learns the short phrases “exit is blocked” and “printer is slow” before you try priority labels in the second program. The small vocabulary makes the training loop easy to trace.

Try changing the adaptation learning rate. Compare the loss on the new examples and the original examples. A gain on the new task and a regression on the earlier task is a sign to adjust the training recipe.

## What does the model learn from three words?

Write “exit is blocked” on paper. Cover the last two words. From “exit” the first target is “is”. Reveal “is” and the next target becomes “blocked”. You get two training decisions from one three-word row.

Read the two slices side by side. The input drops the final word and the target drops the first. Flattening joins the batch and time axes so each row of scores lines up with one target. A gradient measures how the loss changes as a weight moves. For plain gradient descent, a weight of 0.6 with gradient 0.2 and step size 0.1 becomes 0.58. AdamW adjusts the step using past gradients.

Compare the two original-text losses. If the second climbs while new-text loss falls, the model has traded away an earlier skill. Severe loss of old skills is called catastrophic forgetting. Evaluate both skills on fresh examples before deciding whether to keep the update.


## Transformer experiment

Run `python transformer.py` after installing the requirements. The second model reads two reports with priority labels. Leave answer_only off so it learns every next word. Compare the changed tensor count with the predictions. Our run changed 28 tensors and simply switched from always predicting routine to always predicting urgent. It still got one of two cases right.
