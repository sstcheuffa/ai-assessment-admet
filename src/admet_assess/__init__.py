"""Reproducibility and operations assessment tooling for ADMET property models.

The package is deliberately model-agnostic: :mod:`admet_assess.service` takes any
callable that maps SMILES to a frame of predictions, so the validation,
applicability-domain, drift and provenance layers can be put around a model other
than the one this repository assesses.
"""

__all__ = [
    "applicability",
    "chem",
    "drift",
    "provenance",
    "service",
    "validation",
]
