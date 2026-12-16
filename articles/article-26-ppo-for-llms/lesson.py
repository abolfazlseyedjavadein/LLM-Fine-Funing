from math import exp, log, isclose

def clipped_objective(new_logp, old_logp, advantage, epsilon=0.2):
    ratio = exp(new_logp - old_logp)
    bounded = max(1 - epsilon, min(1 + epsilon, ratio))
    return min(ratio * advantage, bounded * advantage)

for advantage in (2., -2.):
    for ratio in (0.6, 1., 1.4):
        print(f"A={advantage:>4.1f}, ratio={ratio:.1f}, objective={clipped_objective(log(ratio), 0, advantage):.2f}")
assert isclose(clipped_objective(log(1.4), 0, 2), 2.4)
assert isclose(clipped_objective(log(1.4), 0, -2), -2.8)
