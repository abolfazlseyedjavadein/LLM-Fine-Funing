import math
import torch
from torch import nn
from torch.nn import functional as F

policy = nn.Parameter(torch.tensor([0., 0.]))
reference = torch.tensor([0., 0.]).log_softmax(dim=0)
beta = 0.2

def objective():
    logp = policy.log_softmax(dim=0)
    margin = (logp[0] - logp[1]) - (reference[0] - reference[1])
    return F.softplus(-beta * margin)

before = objective().item()
assert math.isclose(before, math.log(2), abs_tol=1e-7)
optimizer = torch.optim.SGD([policy], lr=0.4)
for _ in range(70):
    optimizer.zero_grad()
    objective().backward()
    optimizer.step()
assert objective().item() < before
print("Chosen response probability:", policy.detach().softmax(dim=0)[0].item())
