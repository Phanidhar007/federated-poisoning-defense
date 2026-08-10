"""Federated simulation loop: rounds, client selection, aggregation, evaluation.

Each round:
1. sample ``clients_per_round`` clients (seeded identically across aggregation
   rules so every configuration sees exactly the same clients and local data),
2. every selected client runs local GD on its (possibly poisoned) data and
   returns a flattened update vector,
3. the server aggregates the updates with the chosen rule and applies the
   resulting vector to the global model,
4. the server evaluates global accuracy on a held-out clean test set, and --
   for the backdoor attack -- the backdoor trigger success rate (fraction of
   trigger-stamped clean test samples classified as the target class).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .aggregation import robust_aggregate
from .attacks import poison_client_data
from .model import (evaluate_accuracy, flatten_params, load_flat_params,
                    train_client_update)


@dataclass
class ServerConfig:
    rounds: int = 30
    clients_per_round: int = 8
    local_steps: int = 2
    local_lr: float = 0.1
    batch_size: int | None = None
    aggregation: str = "fedavg"          # fedavg | krum | trimmed_mean | median
    krum_f: int = 1                      # expected # Byzantine workers for Krum
    trim_frac: float = 0.25
    poison_type: str | None = None       # None | label_flip | backdoor
    malicious_extra_steps: int = 2       # extra local steps for malicious clients
    malicious_lr_scale: float = 1.0
    seed: int = 0


@dataclass
class RoundResult:
    round_idx: int
    selected: list
    accuracy: float
    backdoor_success: float | None = None


def backdoor_success_rate(model, X_test, trigger_features, trigger_value,
                          target_class):
    """Fraction of trigger-stamped clean test samples predicted as target."""
    Xt = np.array(X_test, dtype=float).copy()
    Xt[:, trigger_features] = trigger_value
    model.eval()
    with torch.no_grad():
        preds = model(torch.as_tensor(Xt, dtype=torch.float32)).argmax(dim=1).numpy()
    return float(np.mean(preds == target_class))


def _poison_cfg(dataset):
    return {
        "trigger_features": dataset.trigger_features,
        "trigger_value": dataset.trigger_value,
        "target_class": dataset.target_class,
        "backdoor_rate": 0.5,
        "label_shift": 1,
    }


def simulate(dataset, model, cfg):
    """Run one federated training run; return the per-round history."""
    rng = np.random.default_rng(cfg.seed)
    clients = dataset.clients
    pcfg = _poison_cfg(dataset)
    history = []
    for r in range(cfg.rounds):
        selected = sorted(
            int(i) for i in rng.choice(len(clients), size=cfg.clients_per_round,
                                       replace=False))
        updates = []
        for cid in selected:
            cl = clients[cid]
            malicious = cl.is_malicious and cfg.poison_type is not None
            if malicious:
                X, y = poison_client_data(cl.X, cl.y, cfg.poison_type,
                                          dataset.n_classes, pcfg, rng)
            else:
                X, y = cl.X, cl.y
            steps = cfg.local_steps + (cfg.malicious_extra_steps if malicious else 0)
            lr = cfg.local_lr * (cfg.malicious_lr_scale if malicious else 1.0)
            updates.append(train_client_update(model, X, y, steps=steps, lr=lr,
                                               batch_size=cfg.batch_size, rng=rng))
        agg = robust_aggregate(updates, method=cfg.aggregation,
                               f=cfg.krum_f, trim_frac=cfg.trim_frac)
        load_flat_params(model, flatten_params(model) + agg)
        acc = evaluate_accuracy(model, dataset.X_test, dataset.y_test)
        bd = None
        if cfg.poison_type == "backdoor":
            bd = backdoor_success_rate(model, dataset.X_test,
                                       dataset.trigger_features,
                                       dataset.trigger_value,
                                       dataset.target_class)
        history.append(RoundResult(r, selected, acc, bd))
    return history
