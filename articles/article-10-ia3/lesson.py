import torch
from torch import nn

activations = torch.tensor([[1., 2.], [2., 1.], [-1., 2.]])
target = activations * torch.tensor([2., 0.5])
scales = nn.Parameter(torch.ones(2))
optimizer = torch.optim.SGD([scales], lr=0.15)

for _ in range(50):
    optimizer.zero_grad()
    error = (activations * scales - target).square().mean()
    error.backward()
    optimizer.step()

assert torch.allclose(scales.detach(), torch.tensor([2., 0.5]), atol=1e-3)
print("Learned feature scales:", scales.detach().tolist())
