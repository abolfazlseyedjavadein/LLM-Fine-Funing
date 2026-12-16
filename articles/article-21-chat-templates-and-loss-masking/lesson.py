vocabulary = {"<pad>": 0, "<user>": 1, "<assistant>": 2, "<end>": 3,
              "exit": 4, "blocked": 5, "urgent": 6}
prefix = [vocabulary[token] for token in ("<user>", "exit", "blocked", "<assistant>")]
reply = [vocabulary[token] for token in ("urgent", "<end>")]
ids = prefix + reply + [vocabulary["<pad>"]]
attention = [1] * (len(prefix) + len(reply)) + [0]
labels = [-100] * len(prefix) + reply + [-100]
assert len(ids) == len(attention) == len(labels)
names = {value: key for key, value in vocabulary.items()}
for current, target in zip(ids[:-1], labels[1:]):
    print(names[current], "→", names[target] if target != -100 else "ignored")
assert sum(label != -100 for label in labels) == 2
