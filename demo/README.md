# Demo

Interactive demo in the AI Shield dark theme. A lightweight **live dashboard** is deployed at https://federated-poisoning-defense.vercel.app (real metrics + figures); this Streamlit app is the full local version.

```bash
python scripts/run_pipeline.py          # first: populate results/metrics.json + figures
streamlit run demo/app.py
```

Shows:
- Stat cards: backdoor success (no defense vs Krum), label-flip accuracy drop, adversary fraction
- The 4-line accuracy-over-rounds comparison chart (interactive: pick configs / experiment)
- Backdoor success before/after and attack-success figures
- Key findings panel


## 🌐 Live demo

https://federated-poisoning-defense.vercel.app — real metrics + figures dashboard (AI Shield theme).
