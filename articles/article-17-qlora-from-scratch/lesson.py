import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(17)

class QuantizedBaseWithAdapter(nn.Module):
    def __init__(self, weight):
        super().__init__()
        scale = max(weight.abs().max().item() / 7, 1e-8)
        self.register_buffer("codes", (weight / scale).round().clamp(-7, 7).to(torch.int8))
        self.register_buffer("scale", torch.tensor(scale))
        self.a = nn.Parameter(torch.randn(1, weight.shape[1]) * 0.1)
        self.b = nn.Parameter(torch.zeros(weight.shape[0], 1))

    def forward(self, x):
        reconstructed = self.codes.float() * self.scale
        return F.linear(x, reconstructed) + F.linear(F.linear(x, self.a), self.b)

model = QuantizedBaseWithAdapter(torch.tensor([[0.1, 0.8], [-0.5, 0.2]]))
x = torch.randn(24, 2)
target = (model(x) + x[:, :1] * torch.tensor([[0.3, -0.6]])).detach()
before = F.mse_loss(model(x), target).item()
codes = model.codes.clone()
optimizer = torch.optim.Adam(model.parameters(), lr=0.07)
for _ in range(120):
    optimizer.zero_grad()
    F.mse_loss(model(x), target).backward()
    optimizer.step()
after = F.mse_loss(model(x), target).item()
assert torch.equal(model.codes, codes) and after < before
print("Only adapter parameters:", [name for name, _ in model.named_parameters()])
print(f"Loss {before:.4f} → {after:.4f}")
