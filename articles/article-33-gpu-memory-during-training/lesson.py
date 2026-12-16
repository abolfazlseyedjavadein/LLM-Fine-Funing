def persistent_bytes(base_parameters, trainable_parameters, weight_bytes=2,
                     gradient_bytes=2, optimizer_bytes=8, master_weight_bytes=0):
    if not 0 <= trainable_parameters <= base_parameters:
        raise ValueError("Trainable count must be between zero and the total.")
    return base_parameters * weight_bytes + trainable_parameters * (
        gradient_bytes + optimizer_bytes + master_weight_bytes
    )

total = 1_000_000_000
for fraction in (1, .01):
    count = int(total * fraction)
    size = persistent_bytes(total, count)
    print(f"{fraction:>5.0%} trainable: {size / 1024**3:.2f} GiB persistent lower bound")
assert persistent_bytes(total, 0) == 2 * total
