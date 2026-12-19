"""Drift detection for the inputs and outputs of a deployed property model.

Two things move after a model is deployed, and neither shows up in its accuracy
metrics because no labels arrive:

* **Input drift** - the chemistry being screened changes. A team moves from a
  kinase series to a macrocycle series and the model is suddenly extrapolating.
* **Output drift** - the distribution of predicted values changes. Sometimes
  that is a real consequence of input drift; sometimes it is a symptom of a
  broken pipeline, e.g. a featuriser change that silently alters every
  prediction.

This module compares a monitoring batch against a stored reference (normally the
training corpus, or the first production window) on each descriptor and on each
prediction column, using two statistics:

* **Population Stability Index (PSI)** on fixed reference quantile bins.
  PSI is the standard in regulated model monitoring because it is bounded,
  interpretable and insensitive to batch size. Conventional reading: < 0.1 no
  material shift, 0.1-0.25 moderate, > 0.25 significant.
* **Two-sample Kolmogorov-Smirnov** for a distribution-free check with a
  p-value, which PSI does not give.

Both are reported, because they disagree in informative ways: KS p-values become
significant for trivially small shifts once a batch is large, while PSI ignores
sample size entirely.

Reference bin edges are computed once, stored, and reused, so that two
monitoring batches are always comparable to each other and not just to the
reference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy import stats

from .chem import descriptor_panel

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    reference_mean: float
    batch_mean: float
    reference_median: float
    batch_median: float
    n_reference: int
    n_batch: int

    @property
    def verdict(self) -> str:
        if self.psi >= PSI_SIGNIFICANT:
            return "significant"
        if self.psi >= PSI_MODERATE:
            return "moderate"
        return "stable"

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "psi": round(self.psi, 4),
            "verdict": self.verdict,
            "ks_statistic": round(self.ks_statistic, 4),
            "ks_pvalue": float(f"{self.ks_pvalue:.3g}"),
            "reference_mean": round(self.reference_mean, 4),
            "batch_mean": round(self.batch_mean, 4),
            "reference_median": round(self.reference_median, 4),
            "batch_median": round(self.batch_median, 4),
            "n_reference": self.n_reference,
            "n_batch": self.n_batch,
        }


def _psi(reference: np.ndarray, batch: np.ndarray, edges: np.ndarray, epsilon: float = 1e-6) -> float:
    """Population Stability Index over pre-computed bin edges."""
    ref_counts, _ = np.histogram(reference, bins=edges)
    bat_counts, _ = np.histogram(batch, bins=edges)
    ref_frac = ref_counts / max(ref_counts.sum(), 1)
    bat_frac = bat_counts / max(bat_counts.sum(), 1)
    # Empty bins would make the log term infinite. Flooring at epsilon is the
    # convention; it bounds the contribution of a bin the batch never visits.
    ref_frac = np.clip(ref_frac, epsilon, None)
    bat_frac = np.clip(bat_frac, epsilon, None)
    return float(np.sum((bat_frac - ref_frac) * np.log(bat_frac / ref_frac)))


def _bin_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile bin edges, deduplicated for features with heavy ties."""
    qs = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(values, qs))
    if len(edges) < 3:  # near-constant feature: fall back to a widened range
        lo, hi = float(values.min()), float(values.max())
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, 3)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


class DriftMonitor:
    """Fit on a reference sample; compare monitoring batches against it."""

    def __init__(self, n_bins: int = 10) -> None:
        self.n_bins = n_bins
        self.feature_names: tuple[str, ...] = ()
        self._edges: dict[str, np.ndarray] = {}
        self._reference: dict[str, np.ndarray] = {}

    def fit_features(self, features: Mapping[str, Sequence[float]]) -> "DriftMonitor":
        """Store a reference distribution for each named numeric feature."""
        names = []
        for name, values in features.items():
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            if len(arr) < 20:
                continue
            self._reference[name] = arr
            self._edges[name] = _bin_edges(arr, self.n_bins)
            names.append(name)
        self.feature_names = tuple(names)
        return self

    def fit_molecules(self, smiles: Iterable[str], extra: Mapping[str, Sequence[float]] | None = None):
        """Convenience: use the standard descriptor panel as the feature set."""
        panel = descriptor_panel(list(smiles))
        features = {name: panel.values[:, i] for i, name in enumerate(panel.names)}
        if extra:
            features.update({k: np.asarray(v, dtype=float) for k, v in extra.items()})
        return self.fit_features(features)

    def compare_features(self, features: Mapping[str, Sequence[float]]) -> list[FeatureDrift]:
        out: list[FeatureDrift] = []
        for name in self.feature_names:
            if name not in features:
                continue
            batch = np.asarray(features[name], dtype=float)
            batch = batch[np.isfinite(batch)]
            if len(batch) == 0:
                continue
            ref = self._reference[name]
            ks = stats.ks_2samp(ref, batch)
            out.append(
                FeatureDrift(
                    feature=name,
                    psi=_psi(ref, batch, self._edges[name]),
                    ks_statistic=float(ks.statistic),
                    ks_pvalue=float(ks.pvalue),
                    reference_mean=float(ref.mean()),
                    batch_mean=float(batch.mean()),
                    reference_median=float(np.median(ref)),
                    batch_median=float(np.median(batch)),
                    n_reference=int(len(ref)),
                    n_batch=int(len(batch)),
                )
            )
        return out

    def compare_molecules(
        self, smiles: Iterable[str], extra: Mapping[str, Sequence[float]] | None = None
    ) -> list[FeatureDrift]:
        panel = descriptor_panel(list(smiles))
        features = {name: panel.values[:, i] for i, name in enumerate(panel.names)}
        if extra:
            features.update({k: np.asarray(v, dtype=float) for k, v in extra.items()})
        return self.compare_features(features)

    @staticmethod
    def report(drifts: Sequence[FeatureDrift]) -> dict:
        """Batch-level summary with an overall verdict."""
        if not drifts:
            return {"n_features": 0, "overall": "no comparable features", "features": []}
        significant = [d.feature for d in drifts if d.verdict == "significant"]
        moderate = [d.feature for d in drifts if d.verdict == "moderate"]
        overall = "significant" if significant else ("moderate" if moderate else "stable")
        return {
            "n_features": len(drifts),
            "overall": overall,
            "max_psi": round(max(d.psi for d in drifts), 4),
            "features_significant": significant,
            "features_moderate": moderate,
            "psi_thresholds": {"moderate": PSI_MODERATE, "significant": PSI_SIGNIFICANT},
            "features": [d.to_dict() for d in sorted(drifts, key=lambda d: -d.psi)],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        np.savez_compressed(
            path,
            meta=np.asarray(json.dumps({"n_bins": self.n_bins, "feature_names": list(self.feature_names)})),
            **{f"ref__{k}": v for k, v in self._reference.items()},
            **{f"edge__{k}": v for k, v in self._edges.items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> "DriftMonitor":
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        obj = cls(n_bins=meta["n_bins"])
        obj.feature_names = tuple(meta["feature_names"])
        obj._reference = {k[5:]: data[k] for k in data.files if k.startswith("ref__")}
        obj._edges = {k[6:]: data[k] for k in data.files if k.startswith("edge__")}
        return obj
