import math
import torch
from torch import nn

torch.manual_seed(9)
query = torch.tensor([[1., 0.]])
real_key = torch.tensor([[1., 1.]])
real_value = torch.tensor([[0., 1.]])
prefix_keys = nn.Parameter(torch.randn(2, 2) * 0.1)
prefix_values = nn.Parameter(torch.zeros(2, 2))
target = torch.tensor([[1., 0.]])

def attend():
    keys = torch.cat((prefix_keys, real_key), dim=0)
    values = torch.cat((prefix_values, real_value), dim=0)
    weights = torch.softmax(query @ keys.T / math.sqrt(query.size(-1)), dim=-1)
    return weights @ values, weights

optimizer = torch.optim.Adam([prefix_keys, prefix_values], lr=0.08)
loss = nn.MSELoss()
before = loss(attend()[0], target).item()
for _ in range(70):
    optimizer.zero_grad()
    loss(attend()[0], target).backward()
    optimizer.step()
result, weights = attend()
assert loss(result, target).item() < before
print("Attention weights:", weights.detach().tolist())
print("Output:", result.detach().tolist())
