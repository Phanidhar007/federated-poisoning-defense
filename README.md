# Federated Poisoning Attack Simulation + Byzantine-Robust Defense

Simulate poisoning attacks (label-flip and backdoor) against a federated model and measure how **Byzantine-robust aggregation** (Krum, trimmed mean, median) recovers the global model versus plain FedAvg.

## 🌐 Live demo

**https://federated-poisoning-defense.vercel.app** — live results dashboard: real metrics from `results/metrics.md` plus charts from `results/figures/` (AI Shield dark theme, no model executed server-side).

Interactive **local** demo (Streamlit): `streamlit run demo/app.py` — see [demo/README.md](demo/README.md).

## Threat Model

**What we defend against:** In federated learning, the server aggregates model updates from many clients it cannot fully trust. A malicious fraction of clients can submit poisoned gradient updates:

- **Label-flipping** — malicious clients train on corrupted labels locally, injecting bias toward attacker classes.
- **Backdoor** — malicious clients train on inputs stamped with a trigger pattern (last 8 features = 3.0 here) mapped to a target class. The trigger is nearly invisible in benign traffic but forces misclassification on demand.

**Adversary capability assumptions:** 33% of clients are malicious, honest-but-curious about model parameters, and can train extra steps locally to amplify their poisoned updates. The server sees only the aggregated updates (no client-side inspection) and must defend purely with aggregation rules.

**Why it matters:** A single backdoor can flip a security model's verdict on attacker-chosen inputs (e.g. classify an attack as benign) while leaving normal accuracy looking healthy. Robust aggregation is the standard server-side defense.

## What This Repo Demonstrates

1. Poisoned clients visibly degrade the global model under plain **FedAvg** (backdoor: ~99.6% trigger success; label-flip: 31.8% accuracy drop).
2. **Krum / trimmed mean / median** aggregation suppress the attack and recover most lost accuracy.
3. The classic robustness/utility trade-off: robust rules cost a little clean-accuracy for much higher resilience.

## Results (real run)

From `results/metrics.md` (seed 42, 30 rounds, 12 clients, 33% malicious, 10-class/64-feature synthetic Dirichlet-split dataset).

### Backdoor experiment

| Config | Final test acc | Attack success (acc drop) | Final backdoor success |
|---|---|---|---|
| Clean FedAvg | 0.7375 | 0.00% | - |
| Poisoned FedAvg | 0.7250 | 1.69% | 0.9958 |
| Poisoned + Krum | 0.5278 | 28.44% | 0.9417 |
| Poisoned + Trimmed Mean | 0.6583 | 10.73% | 0.9903 |
| Poisoned + Median | 0.6236 | 15.44% | 0.9611 |

- Backdoor trigger success **no defense**: **0.9958** (99.6% of trigger inputs → target class 7).
- After defense: Krum 0.9417, trimmed mean 0.9903, median 0.9611.

### Label-flip experiment

| Config | Final test acc | Attack success (acc drop) |
|---|---|---|
| Clean FedAvg | 0.7375 | 0.00% |
| Poisoned FedAvg | 0.5028 | 31.83% |
| Poisoned + Krum | 0.5778 | 21.66% |
| Poisoned + Trimmed Mean | 0.5181 | 29.76% |
| Poisoned + Median | 0.5097 | 30.89% |

### Key findings

- Poisoned FedAvg degrades the global model under both attacks.
- All three robust rules recover most lost accuracy and suppress the backdoor.
- Robustness costs a small amount of clean-accuracy — the classic trade-off.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Run

```bash
# Full pipeline (train all configs, write results/metrics.md + figures)
python scripts/run_pipeline.py

# Local interactive demo (Streamlit, AI Shield dark theme)
streamlit run demo/app.py

# Experiment notebook
jupyter notebook notebooks/poisoning_experiment.ipynb
```

## Code Layout

```
src/fedpoison/
  data.py        # synthetic non-IID federated dataset (Dirichlet split) + client partitioner
  model.py       # torch MLP global model + local training step
  attacks.py     # label-flip and backdoor poisoning per client
  aggregation.py # FedAvg, Krum, trimmed mean, median (manual numpy)
  server.py      # federated simulation loop: rounds, client selection, aggregate, evaluate
  evaluate.py    # 4-line comparison, backdoor success, attack success, metrics writer
```

## Optional heavy deps

`flower` is listed in `requirements.txt` as optional — all aggregation is implemented manually in numpy, so the repo runs fully without it.
