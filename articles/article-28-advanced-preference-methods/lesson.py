import math

def softplus(x):
    return max(0., x) + math.log1p(math.exp(-abs(x)))

short = [-0.8, -0.8]
long = [-0.4] * 5
beta, gamma = 2.0, 0.4
chosen_score = sum(long) / len(long)
rejected_score = sum(short) / len(short)
margin = beta * (chosen_score - rejected_score) - gamma
assert sum(short) > sum(long) and chosen_score > rejected_score
print("Summed scores:", sum(short), sum(long))
print("Averaged scores:", rejected_score, chosen_score)
print("Pair loss:", softplus(-margin))
