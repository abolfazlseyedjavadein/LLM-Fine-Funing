import torch
from torch import nn

torch.manual_seed(7)

class BottleneckAdapter(nn.Module):
    def __init__(self, width, bottleneck):
        super().__init__()
        self.down = nn.Linear(width, bottleneck)
        self.up = nn.Linear(bottleneck, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        return hidden + self.up(torch.tanh(self.down(hidden)))

adapter = BottleneckAdapter(4, 2)
hidden = torch.tensor([[1., 0., -1., 1.], [0., 1., 1., -1.]])
target = hidden + torch.tensor([[0.5, 0., 0., -0.5], [0., 0.5, -0.5, 0.]])
assert torch.equal(adapter(hidden), hidden)
optimizer = torch.optim.Adam(adapter.parameters(), lr=0.05)
loss = nn.MSELoss()
before = loss(adapter(hidden), target).item()
for _ in range(80):
    optimizer.zero_grad()
    loss(adapter(hidden), target).backward()
    optimizer.step()
after = loss(adapter(hidden), target).item()
assert after < before
print(f"Loss {before:.4f} → {after:.4f}")
print(f"Adapter parameters: {sum(p.numel() for p in adapter.parameters())}")
