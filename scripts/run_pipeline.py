"""End-to-end pipeline: build data, run all configurations, write results.

Runs the backdoor + label-flip experiments (5 aggregation configs each),
writes the metrics report and saves figures, then prints a summary to stdout.

Usage:
    python scripts/run_pipeline.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fedpoison.evaluate import PRETTY, run_full_pipeline  # noqa: E402


def _fmt(x):
    return f"{x:.4f}"


def main():
    print("=" * 72)
    print("Federated poisoning attack simulation + Byzantine-robust defense")
    print("=" * 72)
    experiments, dataset, hparams = run_full_pipeline(rounds=30, n_clients=12,
                                                      malicious_frac=0.33)
    print(f"\nDataset: {dataset.n_features} features, {dataset.n_classes} classes, "
          f"{len(dataset.clients)} clients "
          f"({hparams['n_malicious']} malicious), {hparams['rounds']} rounds.")
    print(f"Krum f = {hparams['krum_f']}, clients/round = {hparams['clients_per_round']}")
    print("\n=== Backdoor experiment ===")
    print(f"{'Config':<26}{'Final acc':>12}{'Backdoor':>12}")
    for name in ["clean_fedavg", "poisoned_fedavg", "poisoned_krum",
                 "poisoned_trimmed_mean", "poisoned_median"]:
        r = experiments["backdoor"][name]
        acc = r["history"][-1].accuracy
        bd = r["history"][-1].backdoor_success
        bds = "-" if bd is None else _fmt(bd)
        print(f"{PRETTY[name]:<26}{_fmt(acc):>12}{bds:>12}")
    print("\n=== Label-flip experiment ===")
    for name in ["clean_fedavg", "poisoned_fedavg", "poisoned_krum",
                 "poisoned_trimmed_mean", "poisoned_median"]:
        acc = experiments["label_flip"][name]["history"][-1].accuracy
        print(f"{PRETTY[name]:<26}{_fmt(acc):>12}")
    print("\nFigures + metrics written to results/figures and results/metrics.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
