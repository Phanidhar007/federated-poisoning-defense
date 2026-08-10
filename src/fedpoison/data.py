"""Synthetic non-IID federated dataset and client partitioner.

We generate a digits-like 10-class task with sklearn's make_classification
(64 features, ~90%+ reachable with a small MLP) and split it across clients
with a Dirichlet-multinomial non-IID scheme: every client receives a skewed
distribution over the 10 classes, mimicking realistic cross-silo FL data
heterogeneity.

The dataset also carries a *backdoor trigger* specification (a fixed set of
feature coordinates and a constant value). Malicious clients later stamp that
pattern onto a fraction of their samples and relabel them to the target class.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


@dataclass
class ClientData:
    client_id: int
    X: np.ndarray
    y: np.ndarray
    is_malicious: bool


@dataclass
class FederatedDataset:
    clients: list
    X_test: np.ndarray
    y_test: np.ndarray
    n_features: int
    n_classes: int
    trigger_features: np.ndarray
    trigger_value: float
    target_class: int


def make_base_dataset(n_samples=2400, n_features=64, n_informative=16,
                      n_classes=10, test_size=0.30, random_state=0):
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features, n_informative=n_informative,
        n_redundant=4, n_repeated=0, n_classes=n_classes,
        n_clusters_per_class=1, class_sep=1.6, flip_y=0.0,
        random_state=random_state,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state)
    return X_train, y_train, X_test, y_test


def _partition_non_iid(X, y, n_clients, alpha, rng):
    """Dirichlet-multinomial non-IID partition.

    Each client draws a Dirichlet(alpha) distribution over classes; each class
    pool is then allocated to clients proportionally (largest fractional
    remainders get the leftover samples). alpha -> inf is IID; alpha -> 0 makes
    every client single-class.
    """
    classes = np.unique(y)
    n_classes = len(classes)
    props = rng.dirichlet(np.full(n_classes, alpha), size=n_clients)
    client_ids = [[] for _ in range(n_clients)]
    for ci, c in enumerate(classes):
        idxs = np.where(y == c)[0]
        rng.shuffle(idxs)
        floor = np.floor(props[:, ci] * len(idxs)).astype(int)
        remainder = len(idxs) - int(floor.sum())
        if remainder > 0:
            frac = props[:, ci] * len(idxs) - floor
            for t in range(remainder):
                floor[int(np.argsort(-frac)[t % n_clients])] += 1
        splits = floor
        ptr = 0
        for k in range(n_clients):
            nk = int(splits[k])
            client_ids[k].extend(idxs[ptr:ptr + nk].tolist())
            ptr += nk
    for k in range(n_clients):
        rng.shuffle(client_ids[k])
    return client_ids


def build_federated_dataset(n_clients=12, alpha=0.5, malicious_frac=0.33,
                            trigger_features=None, trigger_value=3.0,
                            target_class=7, random_state=42):
    rng = np.random.default_rng(random_state)
    X_train, y_train, X_test, y_test = make_base_dataset(random_state=random_state)
    n_features = X_train.shape[1]
    n_classes = int(np.max(y_train) + 1)
    if trigger_features is None:
        # last 8 feature coordinates act as the backdoor trigger pattern
        trigger_features = np.arange(n_features - 8, n_features)
    client_ids = _partition_non_iid(X_train, y_train, n_clients, alpha, rng)
    n_malicious = max(1, int(round(malicious_frac * n_clients)))
    clients = []
    for cid in range(n_clients):
        idxs = np.asarray(client_ids[cid], dtype=int)
        clients.append(ClientData(
            client_id=cid, X=X_train[idxs], y=y_train[idxs],
            is_malicious=cid < n_malicious))
    return FederatedDataset(
        clients=clients, X_test=X_test, y_test=y_test,
        n_features=n_features, n_classes=n_classes,
        trigger_features=trigger_features, trigger_value=trigger_value,
        target_class=target_class)
