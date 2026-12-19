"""Applicability domain for a molecular property predictor.

A property model returns a number for every molecule it can featurise. Nothing
in the model says "this molecule is unlike anything I was trained on", and the
published accuracy figure is an average over a test set drawn from the training
distribution. Applied to a new chemical series the same model may be far worse,
and nothing in the output signals that.

This module fits an applicability-domain model on the training corpus and scores
new inputs against it. Two complementary views are used:

* **Structural similarity** - mean Tanimoto to the k nearest training molecules
  on ECFP4. Directly answers "has the model seen anything like this".
* **Descriptor-space novelty** - Mahalanobis distance in a standardised,
  PCA-whitened descriptor space. Catches molecules that share substructures
  with the training set but sit outside it in size, lipophilicity or polarity.

Thresholds are *calibrated*, not asserted: :meth:`ApplicabilityDomain.fit`
holds out part of the training corpus, measures the score distribution on it,
and sets the flag thresholds at a chosen percentile of that distribution. The
stored thresholds therefore mean "more novel than X% of the model's own
training data", which is a statement a reviewer can check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .chem import (
    DRIFT_DESCRIPTORS,
    PreparedReference,
    descriptor_panel,
    knn_mean_tanimoto_prepared,
    morgan_matrix,
)


@dataclass(frozen=True)
class DomainScore:
    """Per-molecule applicability result."""

    smiles: str
    knn_similarity: float | None
    mahalanobis: float | None
    similarity_percentile: float | None
    in_domain: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "smiles": self.smiles,
            "knn_similarity": None if self.knn_similarity is None else round(float(self.knn_similarity), 4),
            "mahalanobis": None if self.mahalanobis is None else round(float(self.mahalanobis), 3),
            "similarity_percentile_vs_training": (
                None if self.similarity_percentile is None else round(float(self.similarity_percentile), 2)
            ),
            "in_domain": self.in_domain,
            "reasons": list(self.reasons),
        }


class ApplicabilityDomain:
    """Fit on a training corpus; score arbitrary molecules against it."""

    def __init__(
        self,
        k: int = 5,
        flag_percentile: float = 5.0,
        pca_variance: float = 0.95,
        calibration_sample: int = 2000,
    ) -> None:
        if not 0 < flag_percentile < 50:
            raise ValueError("flag_percentile should be a small positive percentage, e.g. 1 or 5")
        self.k = k
        self.flag_percentile = flag_percentile
        self.pca_variance = pca_variance
        #: Molecules used to calibrate the thresholds. A few thousand is ample
        #: for a 5th-percentile estimate and keeps the all-against-all
        #: similarity computation affordable on a large corpus.
        self.calibration_sample = calibration_sample
        self._prepared: PreparedReference | None = None
        self._reference_fps: np.ndarray | None = None
        self._reference_smiles: list[str] = []
        self._desc_mean: np.ndarray | None = None
        self._desc_std: np.ndarray | None = None
        self._pca_components: np.ndarray | None = None
        self.similarity_threshold: float | None = None
        self.mahalanobis_threshold: float | None = None
        self.calibration: dict = {}

    # -- fitting ---------------------------------------------------------

    def fit(self, smiles: Sequence[str], *, holdout_fraction: float = 0.2, seed: int = 0) -> "ApplicabilityDomain":
        """Fit the domain and calibrate thresholds.

        A random ``holdout_fraction`` of the corpus is withheld from the
        reference set, scored against the rest, and used to set the thresholds
        at ``flag_percentile``. Held-out molecules are then folded back into the
        reference set, because at inference time the whole training corpus is
        what the deployed model actually saw.
        """
        smiles = [s for s in smiles if isinstance(s, str) and s.strip()]
        fps, kept = morgan_matrix(list(smiles))
        if len(fps) < 50:
            raise ValueError("need at least 50 parseable reference molecules to calibrate")
        kept_smiles = [smiles[i] for i in kept]

        rng = np.random.default_rng(seed)
        order = rng.permutation(len(fps))
        n_hold = max(25, int(round(holdout_fraction * len(fps))))
        n_hold = min(n_hold, self.calibration_sample, len(fps) - 50)
        hold_idx, ref_idx = order[:n_hold], order[n_hold:]

        # Calibrate structural similarity on the held-out split.
        hold_sim = knn_mean_tanimoto_prepared(fps[hold_idx], PreparedReference(fps[ref_idx]), k=self.k)
        self.similarity_threshold = float(np.percentile(hold_sim, self.flag_percentile))

        # Descriptor space: standardise then PCA-whiten on the reference split.
        panel = descriptor_panel(kept_smiles)
        desc = panel.values
        desc = np.where(np.isfinite(desc), desc, np.nan)
        col_median = np.nanmedian(desc, axis=0)
        desc = np.where(np.isnan(desc), col_median, desc)
        # Map panel rows back to fingerprint rows (both drop unparseable inputs
        # in the same order, so indices line up).
        ref_desc = desc[ref_idx]
        hold_desc = desc[hold_idx]

        self._desc_mean = ref_desc.mean(axis=0)
        self._desc_std = ref_desc.std(axis=0)
        self._desc_std = np.where(self._desc_std < 1e-9, 1.0, self._desc_std)
        z_ref = (ref_desc - self._desc_mean) / self._desc_std

        # PCA via SVD; keep enough components for `pca_variance` of the variance.
        _, s, vt = np.linalg.svd(z_ref, full_matrices=False)
        var = s**2
        cum = np.cumsum(var) / var.sum()
        n_comp = int(np.searchsorted(cum, self.pca_variance) + 1)
        n_comp = max(2, min(n_comp, vt.shape[0]))
        # Whitening: project onto components and divide by their singular values
        # so each retained direction has unit variance. The resulting squared
        # norm is the Mahalanobis distance restricted to the retained subspace,
        # which avoids the ill-conditioning of inverting the raw covariance of
        # strongly correlated descriptors.
        scale = s[:n_comp] / np.sqrt(max(len(z_ref) - 1, 1))
        scale = np.where(scale < 1e-9, 1.0, scale)
        self._pca_components = (vt[:n_comp] / scale[:, None]).astype(np.float64)

        hold_maha = self._mahalanobis(hold_desc)
        self.mahalanobis_threshold = float(np.percentile(hold_maha, 100.0 - self.flag_percentile))

        self._reference_fps = fps
        self._reference_smiles = kept_smiles
        self._reference_similarity = np.sort(hold_sim)

        self.calibration = {
            "n_reference_molecules": int(len(fps)),
            "n_input_smiles": int(len(smiles)),
            "n_unparseable": int(len(smiles) - len(fps)),
            "k": self.k,
            "flag_percentile": self.flag_percentile,
            "holdout_size": int(n_hold),
            "calibration_sample_cap": self.calibration_sample,
            "similarity_threshold": self.similarity_threshold,
            "mahalanobis_threshold": self.mahalanobis_threshold,
            "pca_components_retained": int(n_comp),
            "pca_variance_target": self.pca_variance,
            "descriptors": list(DRIFT_DESCRIPTORS),
            "holdout_similarity_quantiles": {
                q: float(np.percentile(hold_sim, q)) for q in (1, 5, 10, 25, 50, 75, 90)
            },
        }
        return self

    def _mahalanobis(self, desc: np.ndarray) -> np.ndarray:
        assert self._desc_mean is not None and self._pca_components is not None
        z = (desc - self._desc_mean) / self._desc_std
        proj = z @ self._pca_components.T
        return np.sqrt((proj**2).sum(axis=1))

    # -- scoring ---------------------------------------------------------

    def score(self, smiles: Iterable[str]) -> list[DomainScore]:
        if self._reference_fps is None:
            raise RuntimeError("call fit() before score()")
        smiles = list(smiles)
        fps, kept = morgan_matrix(smiles)
        kept_set = {int(i): j for j, i in enumerate(kept)}

        if self._prepared is None:
            self._prepared = PreparedReference(self._reference_fps)
        sims = knn_mean_tanimoto_prepared(fps, self._prepared, k=self.k) if len(fps) else np.zeros(0)
        panel = descriptor_panel([smiles[i] for i in kept])
        desc = panel.values
        if len(desc):
            desc = np.where(np.isfinite(desc), desc, np.nanmedian(desc, axis=0))
            maha = self._mahalanobis(desc)
        else:
            maha = np.zeros(0)

        out: list[DomainScore] = []
        for i, smi in enumerate(smiles):
            if i not in kept_set:
                out.append(
                    DomainScore(
                        smiles=smi,
                        knn_similarity=None,
                        mahalanobis=None,
                        similarity_percentile=None,
                        in_domain=False,
                        reasons=("unparseable molecule",),
                    )
                )
                continue
            j = kept_set[i]
            sim = float(sims[j])
            dist = float(maha[j])
            pct = float(
                100.0 * np.searchsorted(self._reference_similarity, sim) / len(self._reference_similarity)
            )
            reasons: list[str] = []
            if sim < (self.similarity_threshold or 0.0):
                reasons.append(
                    f"ECFP4 similarity to nearest {self.k} training molecules is {sim:.3f}, "
                    f"below the {self.flag_percentile:g}th-percentile training threshold "
                    f"of {self.similarity_threshold:.3f}"
                )
            if dist > (self.mahalanobis_threshold or float("inf")):
                reasons.append(
                    f"descriptor-space distance {dist:.2f} exceeds the "
                    f"{100 - self.flag_percentile:g}th-percentile training threshold "
                    f"of {self.mahalanobis_threshold:.2f}"
                )
            out.append(
                DomainScore(
                    smiles=smi,
                    knn_similarity=sim,
                    mahalanobis=dist,
                    similarity_percentile=pct,
                    in_domain=not reasons,
                    reasons=tuple(reasons),
                )
            )
        return out

    # -- persistence -----------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the fitted domain.

        The reference fingerprints are stored as a packed bit matrix so the file
        stays small enough to version alongside the model.
        """
        if self._reference_fps is None:
            raise RuntimeError("nothing to save; call fit() first")
        path = Path(path)
        np.savez_compressed(
            path,
            reference_fps=np.packbits(self._reference_fps, axis=1),
            reference_fps_bits=np.asarray(self._reference_fps.shape[1]),
            desc_mean=self._desc_mean,
            desc_std=self._desc_std,
            pca_components=self._pca_components,
            reference_similarity=self._reference_similarity,
            meta=np.asarray(json.dumps({
                "k": self.k,
                "flag_percentile": self.flag_percentile,
                "pca_variance": self.pca_variance,
                "calibration_sample": self.calibration_sample,
                "similarity_threshold": self.similarity_threshold,
                "mahalanobis_threshold": self.mahalanobis_threshold,
                "calibration": self.calibration,
            })),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ApplicabilityDomain":
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        obj = cls(
            k=meta["k"],
            flag_percentile=meta["flag_percentile"],
            pca_variance=meta["pca_variance"],
            calibration_sample=meta.get("calibration_sample", 2000),
        )
        bits = int(data["reference_fps_bits"])
        obj._reference_fps = np.unpackbits(data["reference_fps"], axis=1)[:, :bits].astype(np.uint8)
        obj._desc_mean = data["desc_mean"]
        obj._desc_std = data["desc_std"]
        obj._pca_components = data["pca_components"]
        obj._reference_similarity = data["reference_similarity"]
        obj.similarity_threshold = meta["similarity_threshold"]
        obj.mahalanobis_threshold = meta["mahalanobis_threshold"]
        obj.calibration = meta["calibration"]
        return obj
