def quantize_block(weights):
    if not weights:
        raise ValueError("The block must contain a weight")
    peak = max(abs(value) for value in weights)
    if peak == 0:
        return [0] * len(weights), 1.0
    scale = peak / 7
    codes = [max(-7, min(7, round(value / scale))) for value in weights]
    return codes, scale

values = [-0.52, -0.08, 0.14, 0.69]
codes, scale = quantize_block(values)
for original, code in zip(values, codes):
    reconstructed = scale * code
    print(f"{original:>5.2f} → {code:>2} → {reconstructed:>7.4f}, error {abs(original-reconstructed):.4f}")
assert codes[-1] == 7
assert quantize_block([0., 0.])[0] == [0, 0]
