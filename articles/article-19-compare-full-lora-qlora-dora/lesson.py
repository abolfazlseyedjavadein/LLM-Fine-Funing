width, rank = 4096, 8
base = width * width
lora = rank * (width + width)
estimates = [
    ("Full", base, base * 2),
    ("LoRA", lora, base * 2 + lora * 2),
    ("QLoRA", lora, base * 4 // 8 + lora * 2),
    ("DoRA", lora + width, base * 2 + (lora + width) * 2),
]
for name, trainable, storage in estimates:
    print(f"{name:<6} {trainable:>10,} trainable; {storage / 1024**2:7.2f} MiB base + task storage")
assert estimates[2][2] < estimates[1][2]
print("Storage estimates omit optimizer, activations, and quantization metadata.")
