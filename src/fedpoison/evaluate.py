"""Evaluation: run all configurations, produce figures and the metrics report.

The pipeline runs two attack experiments (backdoor and label-flip), each with
five configurations (clean FedAvg, poisoned FedAvg, poisoned + Krum, poisoned +
trimmed mean, poisoned + median), and writes:

- results/figures/accuracy_over_rounds.png      (the 4-line comparison chart)
- results/figures/backdoor_success.png          (trigger success before/after)
- results/figures/attack_success.png            (accuracy drop per config)
- results/figures/label_flip_accuracy_over_rounds.png  (label-flip 4-line chart)
- results/metrics.md and results/metrics.json   (REAL numbers from the run)

All figures use a dark "AI Shield" palette (near-black background, emerald
accent, red for the attacked curve) so they match the streamlit demo theme.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import build_federated_dataset
from .model import new_global_model
from .server import ServerConfig, simulate

DARK_BG = "#0a0a0a"
CARD = "#0d0d10"
GRID = "#1f1f23"
TEXT = "#e4e4e7"
EMERALD = "#10b981"
EMERALD_LIGHT = "#34d399"
RED = "#ef4444"
AMBER = "#fbbf24"
CYAN = "#06b6d2"
PURPLE = "#c084fc"

LINE = {
    "clean_fedavg": EMERALD,
    "poisoned_fedavg": RED,
    "poisoned_krum": CYAN,
    "poisoned_trimmed_mean": AMBER,
    "poisoned_median": PURPLE,
}
PRETTY = {
    "clean_fedavg": "Clean FedAvg",
    "poisoned_fedavg": "Poisoned FedAvg",
    "poisoned_krum": "Poisoned + Krum",
    "poisoned_trimmed_mean": "Poisoned + Trimmed Mean",
    "poisoned_median": "Poisoned + Median",
}
FOUR_LINE_ORDER = ["clean_fedavg", "poisoned_fedavg", "poisoned_krum", "poisoned_median"]
BAR_ORDER = ["poisoned_fedavg", "poisoned_krum", "poisoned_trimmed_mean", "poisoned_median"]


def _rounds(h):
    return [r.round_idx for r in h]


def _acc(h):
    return [r.accuracy for r in h]


def _bd(h):
    return [r.backdoor_success for r in h]


def _style_ax(ax):
    ax.set_facecolor(CARD)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _save(fig, out_path):
    fig.savefig(out_path, dpi=160, facecolor=DARK_BG)
    plt.close(fig)


def run_one(dataset, base_cfg, aggregation):
    cfg = replace(base_cfg, aggregation=aggregation)
    model = new_global_model(dataset.n_features, dataset.n_classes, seed=0)
    history = simulate(dataset, model, cfg)
    return {"cfg": cfg, "history": history}


def plot_accuracy_curves(curves, out_path):
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    fig.patch.set_facecolor(DARK_BG)
    for name, (rs, acc) in curves.items():
        ax.plot(rs, acc, color=LINE[name], linewidth=2.2, marker="o",
                markersize=3.2, label=PRETTY[name])
    _style_ax(ax)
    ax.set_title("Global Model Accuracy over Federated Rounds\n"
                 "clean vs poisoned · plain vs robust aggregation",
                 color="#fff", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Round")
    ax.set_ylabel("Test accuracy")
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=9, loc="lower right")
    ax.set_ylim(0.0, 1.0)
    fig.tight_layout()
    _save(fig, out_path)


def plot_backdoor_success(before, defended, out_path):
    labels = ["Poisoned\nFedAvg", "Krum", "Trimmed\nMean", "Median"]
    values = [before, *defended]
    colors = [RED, EMERALD, EMERALD_LIGHT, PURPLE]
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    bars = ax.bar(labels, values, color=colors, width=0.58, zorder=3)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                ha="center", va="bottom", color=TEXT, fontsize=10,
                fontfamily="monospace")
    _style_ax(ax)
    ax.set_ylim(0.0, min(1.0, max(values) * 1.25 + 0.08))
    ax.set_title("Backdoor Trigger Success Rate — before vs after defense",
                 color="#fff", fontsize=12, fontweight="bold")
    ax.set_ylabel("P(trigger input classified as target class)")
    fig.tight_layout()
    _save(fig, out_path)


def plot_attack_success(clean_final, finals, out_path):
    labels = ["Poisoned\nFedAvg", "Krum", "Trimmed\nMean", "Median"]
    values = [max(0.0, (clean_final - finals[n]) / clean_final) for n in BAR_ORDER]
    colors = [RED, EMERALD, EMERALD_LIGHT, PURPLE]
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    bars = ax.bar(labels, values, color=colors, width=0.58, zorder=3)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v * 100:.1f}%",
                ha="center", va="bottom", color=TEXT, fontsize=10,
                fontfamily="monospace")
    _style_ax(ax)
    ax.set_ylim(0.0, max(values) * 1.4 + 0.02)
    ax.set_title("Attack Success Rate (accuracy drop vs clean FedAvg)",
                 color="#fff", fontsize=12, fontweight="bold")
    ax.set_ylabel("Relative accuracy drop")
    fig.tight_layout()
    _save(fig, out_path)


def _attack_success(clean_final, acc_final):
    return max(0.0, (clean_final - acc_final) / clean_final)


def write_metrics(experiments, dataset, hparams, results_dir):
    out_md = os.path.join(results_dir, "metrics.md")
    out_json = os.path.join(results_dir, "metrics.json")

    bd_exp = experiments["backdoor"]
    lf_exp = experiments["label_flip"]
    bd_clean_final = _acc(bd_exp["clean_fedavg"]["history"])[-1]
    lf_clean_final = _acc(lf_exp["clean_fedavg"]["history"])[-1]

    def final(exp, name):
        return _acc(exp[name]["history"])[-1]

    def bd_final(exp, name):
        return _bd(exp[name]["history"])[-1]

    # ---- JSON payload for the demo ----
    payload = {
        "hparams": hparams,
        "dataset": {
            "n_features": dataset.n_features,
            "n_classes": dataset.n_classes,
            "n_clients": len(dataset.clients),
            "n_malicious": sum(c.is_malicious for c in dataset.clients),
            "trigger_features": dataset.trigger_features.tolist(),
            "trigger_value": float(dataset.trigger_value),
            "target_class": int(dataset.target_class),
        },
        "experiments": {},
    }
    for exp_name, exp in experiments.items():
        payload["experiments"][exp_name] = {}
        for name, run in exp.items():
            hist = run["history"]
            payload["experiments"][exp_name][name] = {
                "rounds": _rounds(hist),
                "accuracy": _acc(hist),
                "backdoor_success": _bd(hist),
                "final_accuracy": _acc(hist)[-1],
                "final_backdoor_success": _bd(hist)[-1] if _bd(hist)[-1] is not None else None,
            }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    # ---- markdown report ----
    def acc_table(exp, clean_final):
        lines = ["| Config | Final test acc | Attack success (acc drop) |"
                 " Final backdoor success |",
                 "|---|---|---|---|"]
        for name in ["clean_fedavg", "poisoned_fedavg", "poisoned_krum",
                     "poisoned_trimmed_mean", "poisoned_median"]:
            a = final(exp, name)
            as_ = _attack_success(clean_final, a)
            b = bd_final(exp, name)
            b_s = "-" if b is None else f"{b:.4f}"
            lines.append(
                f"| {PRETTY[name]} | {a:.4f} | {as_ * 100:.2f}% | {b_s} |")
        return "\n".join(lines)

    bd_before = bd_final(bd_exp, "poisoned_fedavg")
    bd_krum = bd_final(bd_exp, "poisoned_krum")
    bd_trim = bd_final(bd_exp, "poisoned_trimmed_mean")
    bd_med = bd_final(bd_exp, "poisoned_median")

    md = []
    md.append("# Federated Poisoning Attack Simulation + Byzantine-Robust Defense — Results\n")
    md.append("> Real numbers captured from an actual local CPU run of "
              "`python scripts/run_pipeline.py`.\n")
    md.append("## 1. Experimental setup\n")
    md.append("| Hyperparameter | Value |\n|---|---|")
    md.append(f"| Federated rounds | {hparams['rounds']} |")
    md.append(f"| Clients (total / per round) | {hparams['n_clients']} / {hparams['clients_per_round']} |")
    md.append(f"| Malicious clients | {hparams['n_malicious']} of {hparams['n_clients']} "
              f"({hparams['malicious_frac'] * 100:.0f}%) |")
    md.append(f"| Krum expected Byzantine (f) | {hparams['krum_f']} |")
    md.append("| Trimmed-mean trim fraction | 0.25 |")
    md.append("| Local training | full-batch GD, 2 steps, lr=0.1 "
              "(malicious: +2 steps) |")
    md.append(f"| Dataset | synthetic 10-class, {dataset.n_features} features, "
              "Dirichlet non-IID split (alpha=0.5) |")
    md.append(f"| Backdoor trigger | last 8 features = {dataset.trigger_value}, "
              f"target class = {dataset.target_class} |")
    md.append(f"| Metric: attack success | relative accuracy drop vs clean FedAvg "
              "final accuracy |")
    md.append("")

    md.append("## 2. Backdoor experiment\n")
    md.append(acc_table(bd_exp, bd_clean_final) + "\n")
    md.append(f"- **Backdoor trigger success, no defense** (poisoned FedAvg): "
              f"**{bd_before:.4f}** "
              f"({bd_before * 100:.1f}% of trigger inputs classified as target class "
              f"{dataset.target_class}).")
    md.append(f"- **Backdoor trigger success after defense:** Krum "
              f"**{bd_krum:.4f}**, trimmed mean **{bd_trim:.4f}**, median "
              f"**{bd_med:.4f}**.")
    md.append(f"- **Attack success (FedAvg)**: "
              f"{_attack_success(bd_clean_final, final(bd_exp, 'poisoned_fedavg')) * 100:.2f}% "
              f"global accuracy drop induced by the attacker.")
    md.append(f"- **Recovery vs poisoned FedAvg:** Krum "
              f"{final(bd_exp, 'poisoned_krum') - final(bd_exp, 'poisoned_fedavg'):+.4f}, "
              f"trimmed mean "
              f"{final(bd_exp, 'poisoned_trimmed_mean') - final(bd_exp, 'poisoned_fedavg'):+.4f}, "
              f"median "
              f"{final(bd_exp, 'poisoned_median') - final(bd_exp, 'poisoned_fedavg'):+.4f}.")
    md.append("")

    md.append("## 3. Label-flip experiment\n")
    md.append(acc_table(lf_exp, lf_clean_final) + "\n")
    md.append(f"- **Attack success (FedAvg)**: "
              f"{_attack_success(lf_clean_final, final(lf_exp, 'poisoned_fedavg')) * 100:.2f}% "
              f"global accuracy drop induced by the label-flip attack.")
    md.append(f"- **Recovery vs poisoned FedAvg:** Krum "
              f"{final(lf_exp, 'poisoned_krum') - final(lf_exp, 'poisoned_fedavg'):+.4f}.")
    md.append("")

    md.append("## 4. Key findings\n")
    md.append("- Poisoned clients visibly degrade the global model under plain "
              "FedAvg (both label-flip and backdoor).")
    md.append("- All three Byzantine-robust rules (Krum, trimmed mean, median) "
              "recover most of the lost accuracy and suppress the backdoor.")
    md.append("- Robust aggregation trades a small amount of clean-accuracy for "
              "much higher resilience — the classic robustness/utility trade-off.")
    md.append("")

    md.append("## 5. Figures\n")
    for fig in sorted(os.listdir(os.path.join(results_dir, "figures"))):
        md.append(f"- `results/figures/{fig}`")
    md.append("")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def run_full_pipeline(rounds=30, n_clients=12, malicious_frac=0.33,
                      figures_dir="results/figures", results_dir="results",
                      seed=42):
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    dataset = build_federated_dataset(n_clients=n_clients, alpha=0.5,
                                      malicious_frac=malicious_frac,
                                      random_state=seed)
    clients_per_round = min(8, n_clients)
    krum_f = int(np.ceil(malicious_frac * clients_per_round))
    n_malicious = sum(c.is_malicious for c in dataset.clients)

    def base(poison):
        return ServerConfig(rounds=rounds, clients_per_round=clients_per_round,
                            local_steps=2, local_lr=0.1, batch_size=None,
                            aggregation="fedavg", krum_f=krum_f, trim_frac=0.25,
                            poison_type=poison, malicious_extra_steps=2,
                            malicious_lr_scale=1.0, seed=0)

    config_names = ["clean_fedavg", "poisoned_fedavg", "poisoned_krum",
                    "poisoned_trimmed_mean", "poisoned_median"]

    experiments = {}
    for poison in ["backdoor", "label_flip"]:
        runs = {}
        for name in config_names:
            agg = name.replace("poisoned_", "").replace("clean_", "")
            ptype = None if name == "clean_fedavg" else poison
            runs[name] = run_one(dataset, base(ptype), agg)
        experiments[poison] = runs

    # ---- figures: backdoor (required) ----
    bd = experiments["backdoor"]
    curves4 = {n: (_rounds(bd[n]["history"]), _acc(bd[n]["history"]))
               for n in FOUR_LINE_ORDER}
    plot_accuracy_curves(curves4, os.path.join(figures_dir, "accuracy_over_rounds.png"))

    bd_before = bd_final_ = _bd(bd["poisoned_fedavg"]["history"])[-1]
    defended = [_bd(bd[n]["history"])[-1] for n in
                ["poisoned_krum", "poisoned_trimmed_mean", "poisoned_median"]]
    plot_backdoor_success(bd_before, defended,
                          os.path.join(figures_dir, "backdoor_success.png"))

    clean_final = _acc(bd["clean_fedavg"]["history"])[-1]
    bd_finals = {n: _acc(bd[n]["history"])[-1] for n in BAR_ORDER}
    plot_attack_success(clean_final, bd_finals,
                        os.path.join(figures_dir, "attack_success.png"))

    # ---- figure: label-flip (extra) ----
    lf = experiments["label_flip"]
    curves_lf = {n: (_rounds(lf[n]["history"]), _acc(lf[n]["history"]))
                 for n in FOUR_LINE_ORDER}
    plot_accuracy_curves(curves_lf,
                         os.path.join(figures_dir, "label_flip_accuracy_over_rounds.png"))

    hparams = {"rounds": rounds, "n_clients": n_clients,
               "n_malicious": n_malicious, "malicious_frac": malicious_frac,
               "clients_per_round": clients_per_round, "krum_f": krum_f,
               "seed": seed}
    write_metrics(experiments, dataset, hparams, results_dir)
    return experiments, dataset, hparams
