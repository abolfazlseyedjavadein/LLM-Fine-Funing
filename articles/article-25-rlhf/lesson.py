from math import exp, log

reference = [0.7, 0.3]
rewards = [0.0, 1.0]

def improved_policy(beta):
    weighted = [ref * exp(reward / beta) for ref, reward in zip(reference, rewards)]
    return [weight / sum(weighted) for weight in weighted]

for beta in (0.25, 0.5, 2.0):
    policy = improved_policy(beta)
    reward = sum(p * r for p, r in zip(policy, rewards))
    kl = sum(p * log(p / q) for p, q in zip(policy, reference))
    assert abs(sum(policy) - 1) < 1e-12
    print(f"beta={beta}, probability of better answer={policy[1]:.3f}, reward={reward:.3f}, KL={kl:.3f}")
