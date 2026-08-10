# Demo

Local interactive demo (AI Shield dark theme). NOT deployed — heavy deps can't run on serverless.

```bash
python scripts/run_pipeline.py          # first: populate results/metrics.json + figures
streamlit run demo/app.py
```

Shows:
- Stat cards: backdoor success (no defense vs Krum), label-flip accuracy drop, adversary fraction
- The 4-line accuracy-over-rounds comparison chart (interactive: pick configs / experiment)
- Backdoor success before/after and attack-success figures
- Key findings panel
