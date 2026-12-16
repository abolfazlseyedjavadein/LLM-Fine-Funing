import copy
import torch
from torch import nn
from torch.nn.functional import cross_entropy

torch.manual_seed(8)
torch.set_num_threads(1)
vocabulary = "birds can fly planes workers report problems exit is blocked printer slow".split()

def batch(*sentences):
    return torch.tensor([[vocabulary.index(word) for word in text.split()] for text in sentences])

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        size = len(vocabulary)
        self.embedding = nn.Embedding(size, 12)
        self.recurrent = nn.GRU(12, 16, batch_first=True)
        self.head = nn.Linear(16, size)

    def forward(self, token_ids):
        hidden, _ = self.recurrent(self.embedding(token_ids))
        return self.head(hidden)

def loss_on(model, ids):
    prediction = model(ids[:, :-1])
    return cross_entropy(prediction.flatten(0, 1), ids[:, 1:].reshape(-1))

def train(model, ids, steps, rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_on(model, ids)
        loss.backward()
        optimizer.step()

original_text = batch("birds can fly", "planes can fly", "workers report problems")
new_text = batch("exit is blocked", "printer is slow")
model = TinyLM()
train(model, original_text, steps=45, rate=0.03)
starting_weights = copy.deepcopy(model.state_dict())

model = TinyLM()
model.load_state_dict(starting_weights)
print(f"Original-text loss before adaptation: {loss_on(model, original_text).item():.3f}")
before = loss_on(model, new_text).item()
train(model, new_text, steps=30, rate=0.01)
after = loss_on(model, new_text).item()
changed = [name for name, value in model.state_dict().items() if not torch.equal(value, starting_weights[name])]
assert len(changed) == len(starting_weights) and after < before
print(f"New-task loss {before:.3f} → {after:.3f}")
print(f"Original-text loss after adaptation: {loss_on(model, original_text).item():.3f}")
print("Updated:", ", ".join(changed))
