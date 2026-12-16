x = [2.0, 1.0]
a, b = [1.0, -1.0], [2.0, 1.0]
scale = 0.5
base = [[1.0, 0.0], [0.0, 1.0]]
compressed = sum(weight * value for weight, value in zip(a, x))
delta = [scale * weight * compressed for weight in b]
original = [sum(w * v for w, v in zip(row, x)) for row in base]
adapted = [value + change for value, change in zip(original, delta)]
merged = [[weight + scale * b[i] * a[j] for j, weight in enumerate(row)]
          for i, row in enumerate(base)]
merged_output = [sum(w * v for w, v in zip(row, x)) for row in merged]
assert adapted == merged_output == [3.0, 1.5]
print("Original:", original, "LoRA correction:", delta, "Adapted:", adapted)
