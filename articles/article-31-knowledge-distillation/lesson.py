import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
teacher = torch.tensor([[2.5, 1.4, -0.5]])
student = nn.Parameter(torch.zeros(1, 3))
target = torch.tensor([0])
temperature = 2.
soft_teacher = F.softmax(teacher / temperature, dim=-1)

def soft_loss():
    return F.kl_div(F.log_softmax(student / temperature, dim=-1), soft_teacher, reduction="batchmean")

optimizer = torch.optim.SGD([student], lr=0.25)
initial = soft_loss().item()
for _ in range(80):
    optimizer.zero_grad()
    (0.25 * F.cross_entropy(student, target) + 0.75 * temperature**2 * soft_loss()).backward()
    optimizer.step()
assert soft_loss().item() < initial
print("Teacher:", teacher.softmax(-1).tolist())
print("Student:", student.detach().softmax(-1).tolist())
