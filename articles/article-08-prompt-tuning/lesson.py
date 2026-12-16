import torch
from torch import nn

torch.manual_seed(8)
torch.set_num_threads(1)
attention = nn.MultiheadAttention(4, 1, batch_first=True).requires_grad_(False)
head = nn.Linear(4, 2).requires_grad_(False)
tokens = torch.randn(1, 3, 4)
prompt = nn.Parameter(torch.zeros(1, 2, 4))
target = torch.tensor([1])

def score():
    shared_prompt = prompt.expand(tokens.size(0), -1, -1)
    combined = torch.cat((shared_prompt, tokens), dim=1)
    attended, _ = attention(combined[:, -1:], combined, combined, need_weights=False)
    return head(attended[:, 0])

optimizer = torch.optim.Adam([prompt], lr=0.1)
objective = nn.CrossEntropyLoss()
before = objective(score(), target).item()
for _ in range(80):
    optimizer.zero_grad()
    objective(score(), target).backward()
    optimizer.step()
after = objective(score(), target).item()
assert prompt.grad is not None and after < before
assert all(weight.grad is None for weight in attention.parameters())
print(f"Five positions after prepending the prompt. Loss {before:.3f} → {after:.3f}")
