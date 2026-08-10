"""Small torch MLP global model + local training step.

Each client runs a few full-batch gradient-descent steps on its *local* data
starting from the current global model and returns the flattened parameter
update ``w_after - w_before`` (the per-client contribution to aggregation).
This mirrors the classic FedAvg protocol while keeping the code tiny enough to
run on CPU in seconds.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)


class MLP(nn.Module):
    """Small fully-connected net: 64 -> 128 -> 128 -> n_classes."""

    def __init__(self, n_features, n_classes, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def flatten_params(model):
    parts = [p.detach().cpu().numpy().reshape(-1) for p in model.parameters()]
    return np.concatenate(parts)


def load_flat_params(model, flat):
    with torch.no_grad():
        offset = 0
        for p in model.parameters():
            n = p.numel()
            p.copy_(torch.as_tensor(flat[offset:offset + n], dtype=p.dtype)
                    .reshape(p.shape))
            offset += n


def evaluate_accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32))
        preds = logits.argmax(dim=1).numpy()
    return float(np.mean(preds == y))


def train_client_update(global_model, X, y, steps=2, lr=0.1,
                        batch_size=None, rng=None):
    """Run local full-batch GD on a client dataset.

    Returns the flattened update vector ``w_after - w_before``. Poisoning
    strength is controlled upstream by handing the client poisoned data and/or
    by giving malicious clients extra local steps.
    """
    model = copy.deepcopy(global_model)
    model.train()
    flat0 = flatten_params(model)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = len(Xt)
    for _ in range(steps):
        if batch_size is None or batch_size >= n:
            idx = np.arange(n)
        else:
            idx = rng.choice(n, size=batch_size, replace=False)
        opt.zero_grad()
        loss = loss_fn(model(Xt[idx]), yt[idx])
        loss.backward()
        opt.step()
    return flatten_params(model) - flat0


def new_global_model(n_features, n_classes, seed=0):
    set_seed(seed)
    return MLP(n_features, n_classes)
