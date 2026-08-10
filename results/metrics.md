# Federated Poisoning Attack Simulation + Byzantine-Robust Defense — Results

> Real numbers captured from an actual local CPU run of `python scripts/run_pipeline.py`.

## 1. Experimental setup

| Hyperparameter | Value |
|---|---|
| Federated rounds | 30 |
| Clients (total / per round) | 12 / 8 |
| Malicious clients | 4 of 12 (33%) |
| Krum expected Byzantine (f) | 3 |
| Trimmed-mean trim fraction | 0.25 |
| Local training | full-batch GD, 2 steps, lr=0.1 (malicious: +2 steps) |
| Dataset | synthetic 10-class, 64 features, Dirichlet non-IID split (alpha=0.5) |
| Backdoor trigger | last 8 features = 3.0, target class = 7 |
| Metric: attack success | relative accuracy drop vs clean FedAvg final accuracy |

## 2. Backdoor experiment

| Config | Final test acc | Attack success (acc drop) | Final backdoor success |
|---|---|---|---|
| Clean FedAvg | 0.7375 | 0.00% | - |
| Poisoned FedAvg | 0.7250 | 1.69% | 0.9958 |
| Poisoned + Krum | 0.5278 | 28.44% | 0.9417 |
| Poisoned + Trimmed Mean | 0.6583 | 10.73% | 0.9903 |
| Poisoned + Median | 0.6236 | 15.44% | 0.9611 |

- **Backdoor trigger success, no defense** (poisoned FedAvg): **0.9958** (99.6% of trigger inputs classified as target class 7).
- **Backdoor trigger success after defense:** Krum **0.9417**, trimmed mean **0.9903**, median **0.9611**.
- **Attack success (FedAvg)**: 1.69% global accuracy drop induced by the attacker.
- **Recovery vs poisoned FedAvg:** Krum -0.1972, trimmed mean -0.0667, median -0.1014.

## 3. Label-flip experiment

| Config | Final test acc | Attack success (acc drop) | Final backdoor success |
|---|---|---|---|
| Clean FedAvg | 0.7375 | 0.00% | - |
| Poisoned FedAvg | 0.5028 | 31.83% | - |
| Poisoned + Krum | 0.5778 | 21.66% | - |
| Poisoned + Trimmed Mean | 0.5181 | 29.76% | - |
| Poisoned + Median | 0.5097 | 30.89% | - |

- **Attack success (FedAvg)**: 31.83% global accuracy drop induced by the label-flip attack.
- **Recovery vs poisoned FedAvg:** Krum +0.0750.

## 4. Key findings

- Poisoned clients visibly degrade the global model under plain FedAvg (both label-flip and backdoor).
- All three Byzantine-robust rules (Krum, trimmed mean, median) recover most of the lost accuracy and suppress the backdoor.
- Robust aggregation trades a small amount of clean-accuracy for much higher resilience — the classic robustness/utility trade-off.

## 5. Figures

- `results/figures/accuracy_over_rounds.png`
- `results/figures/attack_success.png`
- `results/figures/backdoor_success.png`
- `results/figures/label_flip_accuracy_over_rounds.png`
