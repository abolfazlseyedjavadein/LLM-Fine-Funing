def metrics(expected, predicted):
    cases = list(zip(expected, predicted, strict=True))
    tp = sum(actual == result == "urgent" for actual, result in cases)
    fp = sum(actual != "urgent" and result == "urgent" for actual, result in cases)
    fn = sum(actual == "urgent" and result != "urgent" for actual, result in cases)
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)

expected = ["urgent", "urgent", "routine", "routine", "urgent", "routine"]
base = ["urgent", "routine", "routine", "urgent", "routine", "routine"]
tuned = ["urgent", "urgent", "routine", "urgent", "urgent", "routine"]
for name, predicted in (("base", base), ("tuned", tuned)):
    print(name, metrics(expected, predicted))
assert metrics(expected, tuned)["recall"] == 1
