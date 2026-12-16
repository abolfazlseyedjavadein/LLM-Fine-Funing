import re

def integer_reward(answer, expected):
    match = re.fullmatch(r"\s*(?:Answer:\s*)?([+-]?\d+)\s*", answer, flags=re.IGNORECASE)
    return int(bool(match and int(match.group(1)) == expected))

cases = ["8", "Answer: 8", "18", "I considered 8 but my answer is 7"]
for answer in cases:
    print(repr(answer), integer_reward(answer, expected=8), "substring match:", "8" in answer)
assert [integer_reward(answer, 8) for answer in cases] == [1, 1, 0, 0]
