"""Federated Poisoning Defense -- LOCAL Streamlit demo (AI Shield dark theme).

Run locally (NOT deployed):
    streamlit run demo/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Federated Poisoning Defense | AI Shield", layout="wide")

CSS = """<style>
  :root { --bg:#030303; --card:#09090b; --card-95:rgba(9,9,11,.95);
    --border:#18181b; --border-strong:#27272a;
    --emerald-400:#34d399; --emerald-500:#10b981;
    --purple-400:#c084fc; --cyan-500:#06b6d2;
    --red-400:#f87171; --red-500:#ef4444; --amber-400:#fbbf24;
    --text:#ffffff; --text-2:#d4d4d8; --text-3:#a1a1aa; --text-4:#71717a; --text-5:#52525b;
    --font-heading:"Space Grotesk", sans-serif;
    --font-body:"Plus Jakarta Sans", sans-serif;
    --font-mono:ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
  .stApp { background:#030303; color:var(--text); font-family:var(--font-body); }
  h1,h2,h3,h4 { font-family:var(--font-heading); letter-spacing:-0.02em; }
  .grad-title { background:linear-gradient(135deg,#fff,#f4f4f5 50%,#a1a1aa);
    -webkit-background-clip:text; background-clip:text; color:transparent; }
  .grad-accent { background:linear-gradient(90deg,#34d399,#5eead4,#06b6d2);
    -webkit-background-clip:text; background-clip:text; color:transparent; }
  .card { border-radius:16px; border:1px solid var(--border); background:var(--card-95);
    box-shadow:0 20px 50px rgba(0,0,0,.85); padding:20px; margin-bottom:16px; }
  .stat-card { padding:18px 20px; border-radius:16px; border:1px solid var(--border);
    background:var(--card-95); box-shadow:0 8px 30px rgba(0,0,0,.8); margin-bottom:12px; }
  .stat-card .label { font-family:var(--font-mono); font-size:10px; color:var(--text-4);
    letter-spacing:.12em; text-transform:uppercase; margin-bottom:4px; }
  .stat-card .value { font-family:var(--font-mono); font-size:22px; font-weight:800; }
  .badge { font-family:var(--font-mono); font-size:9px; font-weight:700; text-transform:uppercase;
    padding:3px 8px; border-radius:4px; background:rgba(16,185,129,.1); color:var(--emerald-400);
    letter-spacing:.08em; display:inline-block; }
  .badge.danger { background:rgba(239,68,68,.1); color:var(--red-400); }
  .badge.purple { background:rgba(192,132,252,.1); color:var(--purple-400); }
  .badge.warn { background:rgba(245,158,11,.1); color:var(--amber-400); }
  .section-label { font-family:var(--font-mono); font-size:11px; color:var(--emerald-400);
    letter-spacing:.15em; text-transform:uppercase; margin-bottom:6px; display:block; }
  .mono { font-family:var(--font-mono); }
  .muted { color:var(--text-3); }
  .hint { font-family:var(--font-mono); font-size:11px; color:var(--text-4);
    letter-spacing:.08em; text-transform:uppercase; }
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


def _load_metrics():
    mfile = ROOT / "results" / "metrics.json"
    if not mfile.exists():
        return None
    with open(mfile, encoding="utf-8") as fh:
        return json.load(fh)


st.markdown('<span class="section-label">AI SHIELD // BYZANTINE-ROBUST FL</span>',
            unsafe_allow_html=True)
st.markdown('<h1 class="grad-title">Federated Poisoning Attack + Defense</h1>',
            unsafe_allow_html=True)
st.markdown(
    '<p class="muted" style="font-size:15px">Poisoned clients (label-flip / backdoor) attack a '
    'federated model. <span class="grad-accent">Krum / trimmed mean / median</span> aggregation '
    'suppress the attack vs plain FedAvg.</p>', unsafe_allow_html=True)

metrics = _load_metrics()
if not metrics:
    st.markdown('<p class="hint">Run <code>python scripts/run_pipeline.py</code> first to '
                'populate results/metrics.json</p>', unsafe_allow_html=True)
    st.stop()

exp = metrics["experiments"]
ds = metrics["dataset"]

st.markdown('<div class="card"><span class="section-label">MEASURED RESULTS '
            '(from scripts/run_pipeline.py)</span>', unsafe_allow_html=True)

bd = exp["backdoor"]
c1, c2, c3, c4 = st.columns(4)
c1.markdown(
    f'<div class="stat-card"><div class="label">Backdoor success</div>'
    f'<div class="value" style="color:#ef4444">{bd["poisoned_fedavg"]["final_backdoor_success"]*100:.1f}%</div>'
    f'<div class="hint">poisoned FedAvg (no defense)</div></div>', unsafe_allow_html=True)
c2.markdown(
    f'<div class="stat-card"><div class="label">Backdoor success</div>'
    f'<div class="value" style="color:#10b981">{bd["poisoned_krum"]["final_backdoor_success"]*100:.1f}%</div>'
    f'<div class="hint">after Krum defense</div></div>', unsafe_allow_html=True)
lf = exp["label_flip"]
clean_final = lf["clean_fedavg"]["final_accuracy"]
pois_final = lf["poisoned_fedavg"]["final_accuracy"]
c3.markdown(
    f'<div class="stat-card"><div class="label">Label-flip acc drop</div>'
    f'<div class="value" style="color:#ef4444">{(clean_final-pois_final)/clean_final*100:.1f}%</div>'
    f'<div class="hint">vs clean FedAvg</div></div>', unsafe_allow_html=True)
c4.markdown(
    f'<div class="stat-card"><div class="label">Malicious clients</div>'
    f'<div class="value">{ds["n_malicious"]}/{ds["n_clients"]}</div>'
    f'<div class="hint">adversary fraction</div></div>', unsafe_allow_html=True)

st.markdown('<div class="hint" style="margin:8px 0">CONFIGURATION</div>', unsafe_allow_html=True)
conf = metrics["hparams"]
st.markdown(
    f'<div class="muted" style="font-size:12px">rounds={conf["rounds"]} &middot; '
    f'clients/round={conf["clients_per_round"]} &middot; krum_f={conf["krum_f"]} &middot; '
    f'10-class / {ds["n_features"]}-feature Dirichlet split</div>', unsafe_allow_html=True)

fig_dir = ROOT / "results" / "figures"
f_acc = fig_dir / "accuracy_over_rounds.png"
f_bd = fig_dir / "backdoor_success.png"
f_as = fig_dir / "attack_success.png"
col1, col2 = st.columns(2)
if f_acc.exists():
    col1.image(str(f_acc), width="stretch")
if f_bd.exists():
    col2.image(str(f_bd), width="stretch")
if f_as.exists():
    st.image(str(f_as), width="stretch")
st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="card"><span class="section-label">INTERACTIVE CURVE '
            '(loaded from the real run)</span>', unsafe_allow_html=True)

configs = ["clean_fedavg", "poisoned_fedavg", "poisoned_krum",
           "poisoned_trimmed_mean", "poisoned_median"]
pretty = {
    "clean_fedavg": "Clean FedAvg", "poisoned_fedavg": "Poisoned FedAvg",
    "poisoned_krum": "Poisoned + Krum", "poisoned_trimmed_mean": "Poisoned + Trimmed Mean",
    "poisoned_median": "Poisoned + Median",
}
colors = {
    "clean_fedavg": "#10b981", "poisoned_fedavg": "#ef4444",
    "poisoned_krum": "#06b6d2", "poisoned_trimmed_mean": "#fbbf24",
    "poisoned_median": "#c084fc",
}
sel = st.multiselect("Configs to show", configs, default=configs, format_func=lambda x: pretty[x])
exp_sel = st.radio("Experiment", ["backdoor", "label_flip"],
                   format_func=lambda x: "Backdoor" if x == "backdoor" else "Label-flip")
fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor("#0a0a0a")
ax.set_facecolor("#0d0d10")
for name in sel:
    run = exp[exp_sel][name]
    ax.plot(run["rounds"], run["accuracy"], color=colors[name], lw=2.2,
            marker="o", markersize=3, label=pretty[name])
ax.grid(True, color="#1f1f23", linewidth=0.6)
for s in ax.spines.values():
    s.set_color("#1f1f23")
ax.tick_params(colors="#e4e4e7", labelsize=9)
ax.xaxis.label.set_color("#e4e4e7"); ax.yaxis.label.set_color("#e4e4e7")
ax.set_title("Global Model Accuracy over Rounds", color="#fff", fontsize=13, fontweight="bold")
ax.set_xlabel("Round"); ax.set_ylabel("Test accuracy")
ax.legend(frameon=False, labelcolor="#e4e4e7", fontsize=9, loc="lower right")
st.pyplot(fig)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="card"><span class="section-label">KEY FINDINGS</span>'
    '<div class="muted" style="font-size:13px">'
    '&bull; Poisoned FedAvg degrades the global model under both attacks.<br>'
    '&bull; All three Byzantine-robust rules recover most lost accuracy and suppress the backdoor.<br>'
    '&bull; Robustness costs a small amount of clean-accuracy &mdash; the classic '
    'robustness/utility trade-off.</div></div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer" style="text-align:center;color:#52525b;font-size:12px;'
    'padding:2rem 0 0">Federated Poisoning Defense &middot; manual numpy aggregation '
    '&middot; optional drop-in: flower</div>', unsafe_allow_html=True)
