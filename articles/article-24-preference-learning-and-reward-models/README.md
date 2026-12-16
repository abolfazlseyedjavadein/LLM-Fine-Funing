# Part 24. Understanding Preference Learning and Reward Models

A preference dataset says which answer a reviewer liked better. A reward model learns to give the preferred answer a higher score under that review policy.

Install dependencies with `python -m pip install -r requirements.txt`. Run `python lesson.py`.

[Read Part 24](https://codetipsacademy.com/Articles/Details/47) · [Open in Google Colab](https://colab.research.google.com/github/abolfazlseyedjavadein/LLM-Fine-Funing/blob/main/articles/article-24-preference-learning-and-reward-models/notebooks/lesson.ipynb)

## What to inspect

The lab learns a linear score on two toy features. One feature measures whether a reply includes a needed action. The other is response length. Pairs contain competing length examples to reduce the shortcut.

Remove the examples where the shorter response wins. Test whether the reward starts favoring long answers even when they omit the action.

## Does the judge prefer useful answers or long ones?

Give a reviewer two replies to the same report. One says “I’ve opened a repair ticket.” The other repeats the problem in three sentences. The preferred reply contains an action. If it is always shorter, a model could learn to reward brevity instead.

Each row records two features, action present and relative length. Subtract the rejected features from the chosen features. For a linear score without bias, scoring this difference gives the chosen score minus the rejected score. A positive margin puts the pair in the right order.

At a tie the predicted win probability is one half. Training pushes it upward. The held-out difference [1, −1.5] checks a useful answer that is shorter. Also test [1, 1.5] to make sure the action still wins when it takes more words.

