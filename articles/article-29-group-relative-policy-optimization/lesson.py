from statistics import mean, pstdev

def advantages(rewards, epsilon=1e-8):
    center = mean(rewards)
    spread = pstdev(rewards)
    return [(reward - center) / (spread + epsilon) for reward in rewards]

answers = ["8", "7", "eight", "8"]
rewards = [float(answer.strip() in {"8", "eight"}) for answer in answers]
relative = advantages(rewards)
for answer, reward, advantage in zip(answers, rewards, relative):
    print(f"{answer:>5} reward={reward:.0f} advantage={advantage:+.3f}")
assert relative[1] < 0 and relative[0] > 0
assert advantages([1, 1, 1]) == [0, 0, 0]
