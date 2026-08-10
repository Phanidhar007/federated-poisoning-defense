"""Federated poisoning attack simulation + Byzantine-robust defense.

Implements a small federated learning simulator without any external FL
framework (flower is optional):
- synthetic non-IID federated dataset split across clients
- label-flipping and backdoor-trigger poisoning injected per malicious client
- plain FedAvg plus Byzantine-robust aggregation (Krum, trimmed mean, median)
  implemented manually in numpy
- global-model accuracy over rounds, backdoor trigger success and attack
  success metrics, with figures and a markdown metrics report.
"""

from . import data, model, attacks, aggregation, server, evaluate  # noqa: F401

__version__ = "1.0.0"
