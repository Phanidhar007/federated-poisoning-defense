"""Poisoning injection logic per client: label-flipping and backdoor triggers.

Two classic federated-poisoning attacks are implemented:

- Label-flip: a malicious client trains on its own local data but with all
  labels rotated (``y -> (y + shift) mod n_classes``), so every local example
  teaches the wrong class.
- Backdoor: a malicious client stamps a fixed feature pattern (the trigger,
  e.g. the last 8 features set to a constant value) onto a fraction of its
  samples and relabels those samples to the attacker's target class. If the
  attack succeeds, any input carrying the trigger -- even a clean test sample --
  is classified as the target class, while normal accuracy stays high.
"""

from __future__ import annotations

import numpy as np


def label_flip_labels(y, n_classes, shift=1):
    return (np.asarray(y) + shift) % n_classes


def apply_backdoor(X, y, trigger_features, trigger_value, target_class,
                   backdoor_rate, rng):
    """Stamp the trigger on a random subset of samples and relabel to target."""
    X = np.array(X, dtype=float)
    y = np.array(y)
    n = len(X)
    n_poison = max(1, int(round(backdoor_rate * n)))
    idx = rng.choice(n, size=n_poison, replace=False)
    Xp = X.copy()
    Xp[np.ix_(idx, trigger_features)] = trigger_value
    yp = y.copy()
    yp[idx] = target_class
    return Xp, yp


def poison_client_data(X, y, poison_type, n_classes, cfg, rng):
    """Turn a client's clean local data into poisoned local data.

    cfg keys: trigger_features, trigger_value, target_class, backdoor_rate,
    label_shift. Clean clients (or the clean baseline experiment) are returned
    unchanged.
    """
    if poison_type is None or poison_type == "clean":
        return X, y
    if poison_type == "label_flip":
        return X, label_flip_labels(y, n_classes, shift=cfg.get("label_shift", 1))
    if poison_type == "backdoor":
        return apply_backdoor(
            X, y, cfg["trigger_features"], cfg["trigger_value"],
            cfg["target_class"], cfg.get("backdoor_rate", 0.5), rng)
    raise ValueError(f"Unknown poison type: {poison_type!r}")
