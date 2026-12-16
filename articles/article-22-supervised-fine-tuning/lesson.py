import torch
from torch import nn
from torch.nn.functional import cross_entropy

torch.manual_seed(22)
torch.set_num_threads(1)
ids = torch.tensor([[1, 2, 4, 5], [3, 2, 4, 5]])
labels = torch.tensor([[-100, -100, 4, 5], [-100, -100, 4, 5]])
model = nn.Embedding(6, 6)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.15)

def objective():
    logits = model(ids[:, :-1])
    return cross_entropy(logits.flatten(0, 1), labels[:, 1:].reshape(-1), ignore_index=-100)

before = objective().item()
for _ in range(40):
    optimizer.zero_grad()
    objective().backward()
    optimizer.step()
after = objective().item()
assert after < before
print(f"Completion-only loss {before:.3f} → {after:.3f}")
print("Predicted reply ID after assistant marker:", model.weight[2].argmax().item())
