import copy
import io
import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(12)

class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(rank, base.in_features) * 0.1)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, inputs):
        return self.base(inputs) + self.scale * F.linear(F.linear(inputs, self.a), self.b)

    @torch.no_grad()
    def merged(self):
        merged = copy.deepcopy(self.base)
        merged.weight.add_(self.scale * (self.b @ self.a))
        return merged

base = nn.Linear(3, 2)
model = LoRALinear(base, rank=1, alpha=1)
inputs = torch.randn(24, 3)
base_before = base.weight.detach().clone()
target = (base(inputs) + inputs[:, :1] * torch.tensor([[0.7, -0.5]])).detach()
assert torch.equal(model(inputs), base(inputs))
optimizer = torch.optim.Adam([model.a, model.b], lr=0.07)
for _ in range(160):
    optimizer.zero_grad()
    F.mse_loss(model(inputs), target).backward()
    optimizer.step()
assert torch.equal(base_before, base.weight)
assert F.mse_loss(model(inputs), target).item() < 1e-4
buffer = io.BytesIO()
torch.save({"a": model.a.detach(), "b": model.b.detach()}, buffer)
buffer.seek(0)
restored = LoRALinear(copy.deepcopy(base), rank=1, alpha=1)
restored.load_state_dict(torch.load(buffer, weights_only=True), strict=False)
assert torch.allclose(model(inputs), restored(inputs))
assert torch.allclose(model(inputs), restored.merged()(inputs), atol=1e-6)
print("Adapter trained, reloaded, and merged successfully.")
