"""A guarded prediction service around an ADMET model.

This is the piece that turns the other modules into something operable. Every
prediction goes through the same path:

    input -> validation -> applicability domain -> model -> audit record

and a number is released only if validation passed. Out-of-domain inputs still
get a prediction, but it is labelled, and the label is in the audit record as
well as in the response. Rejected inputs get a record too, with the reason,
so the trail answers "what did we refuse" and not only "what did we answer".

The model itself is injected as a callable, so the harness is testable without
loading 10 checkpoints and is not tied to ADMET-AI specifically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

import pandas as pd

from .applicability import ApplicabilityDomain, DomainScore
from .chem import canonical_smiles
from .provenance import AuditTrail, ModelIdentity
from .validation import ValidationPolicy, ValidationResult, summarise, validate_smiles


class PredictFn(Protocol):
    """Anything that maps a list of SMILES to a frame indexed by those SMILES."""

    def __call__(self, smiles: Sequence[str]) -> pd.DataFrame: ...


@dataclass
class GuardedPrediction:
    smiles: str
    canonical_smiles: str | None
    released: bool
    reason: str
    predictions: dict[str, float] = field(default_factory=dict)
    validation: ValidationResult | None = None
    domain: DomainScore | None = None

    def to_dict(self) -> dict:
        return {
            "smiles": self.smiles,
            "canonical_smiles": self.canonical_smiles,
            "released": self.released,
            "reason": self.reason,
            "predictions": self.predictions,
            "validation": self.validation.to_dict() if self.validation else None,
            "applicability_domain": self.domain.to_dict() if self.domain else None,
        }


class GuardedADMETService:
    def __init__(
        self,
        predict_fn: PredictFn,
        *,
        policy: ValidationPolicy,
        domain: ApplicabilityDomain | None = None,
        models: Sequence[ModelIdentity] = (),
        audit_path: str | Path | None = None,
        dataset_manifest: str | Path | None = None,
        endpoints: Sequence[str] | None = None,
        run_label: str = "",
    ) -> None:
        self.predict_fn = predict_fn
        self.policy = policy
        self.domain = domain
        self.endpoints = tuple(endpoints) if endpoints else None
        self.trail = (
            AuditTrail(
                audit_path,
                models=models,
                dataset_manifest=dataset_manifest,
                policy=policy.to_dict(),
                run_label=run_label,
                extra={
                    "applicability_domain": domain.calibration if domain else None,
                    "endpoints_recorded": list(self.endpoints) if self.endpoints else "all",
                },
            )
            if audit_path
            else None
        )

    def predict(self, smiles: Iterable[str]) -> list[GuardedPrediction]:
        smiles = list(smiles)
        validations = [validate_smiles(s, self.policy) for s in smiles]
        canon = [v.canonical_smiles for v in validations]

        passing = [s for s, v in zip(smiles, validations) if v.ok]
        frame = self.predict_fn(passing) if passing else pd.DataFrame()
        if len(frame):
            frame = frame[~frame.index.duplicated(keep="first")]

        domain_scores: dict[str, DomainScore] = {}
        if self.domain is not None and passing:
            for s, score in zip(passing, self.domain.score(passing)):
                domain_scores[s] = score

        out: list[GuardedPrediction] = []
        for smi, validation in zip(smiles, validations):
            if not validation.ok:
                reason = "rejected by input validation: " + "; ".join(
                    f.rule for f in validation.errors
                )
                result = GuardedPrediction(
                    smiles=smi,
                    canonical_smiles=validation.canonical_smiles,
                    released=False,
                    reason=reason,
                    validation=validation,
                )
            else:
                row = frame.loc[smi] if smi in frame.index else None
                if row is None:
                    # The model accepted the molecule through validation but
                    # returned nothing. This must surface, not default to zero.
                    result = GuardedPrediction(
                        smiles=smi,
                        canonical_smiles=validation.canonical_smiles,
                        released=False,
                        reason="model returned no prediction for this molecule",
                        validation=validation,
                        domain=domain_scores.get(smi),
                    )
                else:
                    cols = self.endpoints or [c for c in frame.columns]
                    preds = {c: float(row[c]) for c in cols if c in frame.columns}
                    score = domain_scores.get(smi)
                    if score is not None and not score.in_domain:
                        reason = "released with out-of-domain flag: " + "; ".join(score.reasons)
                    else:
                        reason = "released"
                    result = GuardedPrediction(
                        smiles=smi,
                        canonical_smiles=validation.canonical_smiles,
                        released=True,
                        reason=reason,
                        predictions=preds,
                        validation=validation,
                        domain=score,
                    )

            if self.trail is not None:
                self.trail.record_prediction(
                    raw_input=result.smiles,
                    canonical_smiles=result.canonical_smiles,
                    predictions=result.predictions,
                    validation=result.validation.to_dict() if result.validation else None,
                    applicability=result.domain.to_dict() if result.domain else None,
                    released=result.released,
                    release_reason=result.reason,
                )
            out.append(result)
        return out

    def close(self, extra_summary: dict | None = None) -> dict | None:
        if self.trail is None:
            return None
        return self.trail.close(extra_summary)

    @staticmethod
    def batch_summary(results: Sequence[GuardedPrediction]) -> dict:
        flagged = [r for r in results if r.domain is not None and not r.domain.in_domain]
        return {
            "n": len(results),
            "n_released": sum(1 for r in results if r.released),
            "n_rejected": sum(1 for r in results if not r.released),
            "n_released_out_of_domain": len([r for r in flagged if r.released]),
            "validation": summarise([r.validation for r in results if r.validation]),
        }


def admet_ai_predict_fn(model) -> PredictFn:
    """Adapt :class:`admet_ai.ADMETModel` to the :class:`PredictFn` protocol."""

    def _predict(smiles: Sequence[str]) -> pd.DataFrame:
        if not smiles:
            return pd.DataFrame()
        return model.predict(smiles=list(smiles))

    return _predict


def canonicalise_all(smiles: Iterable[str]) -> list[str | None]:
    return [canonical_smiles(s) for s in smiles]
