"""Tiny GPT-2 experiment. Random initial weights and a local word vocabulary."""
import copy
import torch
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel

torch.manual_seed(42)
torch.set_num_threads(1)
vocab = "the exit is blocked printer slow door clock priority urgent routine".split()


def encode(text):
    return [vocab.index(word) for word in text.split()]


def batch(texts):
    return torch.tensor([encode(text) for text in texts])


config = GPT2Config(vocab_size=len(vocab), n_positions=12, n_embd=32, n_layer=2,
                    n_head=2, resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.,
                    bos_token_id=None, eos_token_id=None, use_cache=False)
base = GPT2LMHeadModel(config)


def fit(model, texts, steps, rate, answer_only=False):
    ids = batch(texts)
    targets = ids.clone()
    if answer_only:
        targets[:, :-1] = -100
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = model(ids, labels=targets).loss
        loss.backward()
        optimizer.step()
    model.eval()
    return loss.item()


# All rows in each batch have the same number of words.
general = ["the door is blocked", "the clock is slow"]
domain = ["the exit is blocked", "the printer is slow"]
fit(base, general, 20, 0.005)

training = [domain[0] + " priority urgent", domain[1] + " priority routine"]
unseen = [general[0] + " priority", general[1] + " priority"]
answers = encode("urgent routine")


def scores(model, prompts):
    logits = model(batch(prompts)).logits[:, -1]
    return logits[:, answers].log_softmax(dim=1)


@torch.no_grad()
def evaluate(model):
    logp = scores(model, unseen)
    print("Predictions:", [vocab[answers[i]] for i in logp.argmax(1).tolist()])
    return -logp.diagonal().mean().item()


print("Base two-label loss:", evaluate(base))

model = copy.deepcopy(base)
fit(model, training, 40, 0.004, answer_only=False)
print("Adapted two-label loss:", evaluate(model))
print("Changed tensors:", sum(not torch.equal(a, b)
      for a, b in zip(base.parameters(), model.parameters())))
