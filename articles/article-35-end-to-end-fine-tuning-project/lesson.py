import argparse
import copy
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import torch
from torch import nn
from torch.nn.functional import cross_entropy, linear

GENERAL = [("printer slow", 0), ("window stuck", 0), ("fire nearby", 1), ("medical help", 1)]
TRAIN = [("exit blocked", 1), ("fire exit blocked", 1), ("water near outlet", 1),
         ("clock slow", 0), ("printer noise", 0), ("window handle loose", 0)]
VALID = [("blocked hallway exit", 1), ("office clock noise", 0)]
TEST = [("blocked emergency doorway", 1), ("printer slow today", 0),
        ("water near an outlet", 1), ("loose window handle", 0)]

def words(text):
    return re.findall(r"[a-z]+", text.casefold())

def word_features(text, vocabulary):
    terms = set(words(text))
    return torch.tensor([float(term in terms) for term in vocabulary])

def tensors(records, vocabulary):
    return torch.stack([word_features(text, vocabulary) for text, _ in records]), torch.tensor([label for _, label in records])

class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(1, base.in_features) * 0.1)
        self.b = nn.Parameter(torch.zeros(2, 1))

    def forward(self, features):
        return self.base(features) + linear(linear(features, self.a), self.b)

def fit(model, data, rate):
    features, labels = data
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=rate)
    for _ in range(60):
        optimizer.zero_grad()
        cross_entropy(model(features), labels).backward()
        optimizer.step()

@torch.no_grad()
def accuracy(model, data):
    features, labels = data
    return (model(features).argmax(-1) == labels).float().mean().item()

def load(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["version"] != "priority-adapter-1":
        raise ValueError("Unrecognized checkpoint version")
    model = Adapter(nn.Linear(len(saved["vocabulary"]), 2))
    model.load_state_dict(saved["weights"])
    return model.eval(), saved["vocabulary"]

def train(path):
    torch.manual_seed(35)
    torch.set_num_threads(1)
    vocabulary = sorted({word for text, _ in GENERAL + TRAIN for word in words(text)})
    base = nn.Linear(len(vocabulary), 2)
    fit(base, tensors(GENERAL, vocabulary), .05)
    validation = tensors(VALID, vocabulary)
    candidates = []
    for rate in (.02, .08):
        torch.manual_seed(35)
        model = Adapter(copy.deepcopy(base))
        fit(model, tensors(TRAIN, vocabulary), rate)
        loss = cross_entropy(model(validation[0]), validation[1]).item()
        print(f"Learning rate {rate}, validation loss {loss:.4f}")
        candidates.append((rate, model, loss))
    rate, model, _ = min(candidates, key=lambda item: item[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": "priority-adapter-1", "vocabulary": vocabulary,
                "weights": model.state_dict()}, path)
    restored, reloaded_words = load(path)
    assert reloaded_words == vocabulary
    assert torch.allclose(model(validation[0]), restored(validation[0]))
    test = tensors(TEST, vocabulary)
    print(f"Selected learning rate: {rate}. Base test accuracy: {accuracy(base, test):.2f}")
    print(f"Reloaded adapter test accuracy: {accuracy(restored, test):.2f}")
    print("Saved", path)

def serve(path, host):
    model, vocabulary = load(path)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if self.path != "/predict" or not 0 < length <= 4096:
                    raise ValueError("Send up to 4096 bytes of JSON to /predict.")
                data = json.loads(self.rfile.read(length))
                report = data["report"]
                if not isinstance(report, str) or not report.strip():
                    raise ValueError("report must be a nonempty string.")
                label = model(word_features(report, vocabulary)).argmax().item()
                status = 200
                payload = {"priority": ("routine", "urgent")[label], "model_version": "priority-adapter-1"}
            except (ValueError, TypeError, KeyError) as error:
                status, payload = 400, {"error": str(error)}
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    with ThreadingHTTPServer((host, 8000), Handler) as server:
        server.serve_forever()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=Path("priority-adapter.pt"))
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    parser.add_argument("--host", default="127.0.0.1")
    serve(args.artifact, args.host) if args.serve else train(args.artifact)
