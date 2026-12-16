import math

def magnitude_direction_update(base_column, low_rank_column, magnitude):
    changed = [weight + update for weight, update in zip(base_column, low_rank_column)]
    length = math.hypot(*changed)
    if length == 0:
        raise ValueError("A zero vector has no direction")
    return [value * magnitude / length for value in changed]

for rank in (4, 16, 64):
    print(rank, "standard:", 16 / rank, "rank-stabilized:", 16 / math.sqrt(rank))
column = magnitude_direction_update([3, 4], [0.2, -0.1], 6)
assert math.isclose(math.hypot(*column), 6)
print("Normalized direction with magnitude 6:", column)
