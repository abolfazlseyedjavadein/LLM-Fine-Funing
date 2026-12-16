import torch
from torch import nn

chosen = torch.tensor([[1., 0.3], [1., 1.0], [1., 0.7]])
rejected = torch.tensor([[0., 1.2], [0., 0.2], [0., 1.1]])
score = nn.Linear(2, 1, bias=False)
nn.init.zeros_(score.weight)
optimizer = torch.optim.SGD(score.parameters(), lr=0.3)
for _ in range(80):
    optimizer.zero_grad()
    margin = score(chosen - rejected)
    nn.functional.softplus(-margin).mean().backward()
    optimizer.step()
heldout = torch.tensor([[1., -1.5]])
assert score(heldout).item() > 0
print("Feature weights:", score.weight.detach().flatten().tolist())
print("Held-out chosen-minus-rejected score:", round(score(heldout).item(), 3))
