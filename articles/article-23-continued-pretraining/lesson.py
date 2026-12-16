from collections import Counter, defaultdict
from math import log

general = ["the birds fly", "the planes fly", "workers open doors"]
domain = ["workers inspect vents", "inspect vents after use", "workers inspect outlets"]
held_out = "workers inspect doors"
vocabulary = set(" ".join(general + domain).split())

def build(sentences):
    counts = defaultdict(Counter)
    for sentence in sentences:
        words = sentence.split()
        for previous, following in zip(words, words[1:]):
            counts[previous][following] += 1
    return counts

def mean_loss(counts, sentence):
    words = sentence.split()
    losses = [-log((counts[a][b] + 1) / (sum(counts[a].values()) + len(vocabulary)))
              for a, b in zip(words, words[1:])]
    return sum(losses) / len(losses)

before = mean_loss(build(general), held_out)
after = mean_loss(build(general + domain), held_out)
assert held_out not in general + domain and after < before
print(f"Held-out domain proxy loss: {before:.3f} → {after:.3f}")
