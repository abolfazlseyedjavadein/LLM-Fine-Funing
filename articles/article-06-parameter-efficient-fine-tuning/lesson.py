def adaptation_cost(input_width, output_width, rank):
    if not 1 <= rank <= min(input_width, output_width):
        raise ValueError("Rank must fit both matrix dimensions")
    full = input_width * output_width
    adapter = rank * (input_width + output_width)
    return full, adapter

for rank in (4, 8, 16):
    full, adapter = adaptation_cost(4096, 4096, rank)
    print(f"Rank {rank:2}: {adapter:>7,} of {full:,} ({100 * adapter/full:.2f}%)")

assert adaptation_cost(4096, 4096, 8) == (16_777_216, 65_536)
