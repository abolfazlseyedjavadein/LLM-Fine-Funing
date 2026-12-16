import torch
from torch import nn

torch.manual_seed(5)
first = nn.Linear(3, 5)
middle = nn.Linear(5, 5)
head = nn.Linear(5, 2)
model = nn.Sequential(first, nn.Tanh(), middle, nn.Tanh(), head)
middle.requires_grad_(False)
frozen_before = middle.weight.detach().clone()

optimizer = torch.optim.SGD(
    (weights for weights in model.parameters() if weights.requires_grad),
    lr=0.2,
)
training_input = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
labels = torch.tensor([0, 1])
optimizer.zero_grad()
loss = nn.functional.cross_entropy(model(training_input), labels)
loss.backward()
optimizer.step()

assert first.weight.grad is not None
assert head.weight.grad is not None
assert middle.weight.grad is None
assert torch.equal(middle.weight.detach(), frozen_before)
print("The first and last layers received gradients. The middle layer stayed frozen.")
