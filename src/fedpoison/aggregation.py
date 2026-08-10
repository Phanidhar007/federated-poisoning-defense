"""Byzantine-robust aggregation rules implemented manually in numpy.

Supported rules (all operate on the matrix of per-client update vectors):

- FedAvg      : plain coordinate-wise mean (vulnerable to a single outlier).
- Krum        : pick the single update whose sum of squared distances to its
                ``n - f - 2`` closest neighbours is smallest (Blanchard et al.,
                NeurIPS 2017). ``f`` is the expected number of Byzantine
                workers among the ``n`` selected.
- TrimmedMean : for each coordinate, drop the ``floor(trim_frac * n)`` largest
                and smallest values and average the rest.
- Median      : coordinate-wise median (max breakdown point of 1/2).
"""

from __future__ import annotations

import numpy as np


def fedavg(updates):
    return np.mean(np.stack(updates, axis=0), axis=0)


def _pairwise_distances(U):
    d = U[:, None, :] - U[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", d, d) + 1e-12)


def krum(updates, f):
    U = np.stack(updates, axis=0)
    n = U.shape[0]
    f = int(min(max(f, 0), n - 2))
    m = max(1, n - f - 2)
    D2 = _pairwise_distances(U) ** 2
    scores = []
    for i in range(n):
        order = np.argsort(D2[i])
        order = order[order != i][:m]
        scores.append(float(D2[i][order].sum()))
    return U[int(np.argmin(scores))]


def trimmed_mean(updates, trim_frac=0.25):
    U = np.stack(updates, axis=0)
    n = U.shape[0]
    k = int(np.floor(trim_frac * n))
    if k < 1:
        return np.mean(U, axis=0)
    Uu = np.sort(U, axis=0)
    return np.mean(Uu[k:n - k], axis=0)


def median(updates):
    return np.median(np.stack(updates, axis=0), axis=0)


def robust_aggregate(updates, method="fedavg", f=1, trim_frac=0.25):
    if method == "fedavg":
        return fedavg(updates)
    if method == "krum":
        return krum(updates, f=f)
    if method == "trimmed_mean":
        return trimmed_mean(updates, trim_frac=trim_frac)
    if method == "median":
        return median(updates)
    raise ValueError(f"Unknown aggregation method: {method!r}")
