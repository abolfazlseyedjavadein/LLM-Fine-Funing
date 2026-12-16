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

from peft import get_peft_model, LoraConfig


def adapt(model):
    options = LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"],
                         fan_in_fan_out=True, task_type="CAUSAL_LM")
    return get_peft_model(copy.deepcopy(model), options)

prompts = [text.rsplit(" ", 1)[0] for text in training]
policy = adapt(base)
optimizer = torch.optim.AdamW(policy.parameters(), lr=0.005)
reference = scores(base, prompts).detach()

for step in range(20):
    old = scores(policy, prompts).detach()
    samples = torch.multinomial(old.exp(), 8, replacement=True)
    correct = torch.tensor([[0], [1]])
    reward = (samples == correct).float()
    centered = reward - reward.mean(1, keepdim=True)
    advantage = centered / (reward.std(1, correction=0, keepdim=True) + 1e-8)
    for _ in range(2):
        current = scores(policy, prompts)
        ratio = (current - old).gather(1, samples).exp()
        gain = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        kl = (current.exp() * (current - reference)).sum(1)
        loss = -gain.mean() + 0.02 * kl.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if step in (0, 19):
        print("Mean sampled reward:", reward.mean().item())
print("Held-out two-label loss:", evaluate(policy))
