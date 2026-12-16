from math import ceil, sqrt

def describe(rank, alpha, shapes):
    count = sum(rank * (input_width + output_width) for input_width, output_width in shapes)
    return count, alpha / rank, alpha / sqrt(rank)

for rank in (4, 8, 16):
    count, standard, stabilized = describe(rank, 16, [(4096, 4096)] * 2)
    print(f"r={rank}: {count:,} values, alpha/r={standard:.2f}, alpha/sqrt(r)={stabilized:.2f}")
examples, microbatch, accumulation = 1_003, 8, 4
updates = ceil(ceil(examples / microbatch) / accumulation)
assert updates == 32
print("Optimizer updates when the final partial group is stepped:", updates)
