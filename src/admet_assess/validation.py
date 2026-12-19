"""Input validation for molecules entering an ADMET prediction service.

The point of this module is that a property-prediction model will return a
number for almost any input it can featurise, including inputs that are not
chemically meaningful or that fall outside anything the model saw in training.
A deployed service needs to reject or flag those *before* the number reaches a
decision, and it needs to say which rule fired.

Checks are deliberately split into ``ERROR`` (the prediction must not be
issued) and ``WARN`` (issue the prediction, but attach the flag to it). The
thresholds are defaults, not truths: every one of them is a constructor
argument so a deployment can set them from its own training corpus, and
:meth:`ValidationPolicy.from_reference` derives the numeric ones from a
reference set rather than from the author's taste.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

import numpy as np
from rdkit import Chem

from .chem import mol_from_smiles


class Severity(str, Enum):
    ERROR = "error"
    WARN = "warn"


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: Severity
    detail: str

    def to_dict(self) -> dict:
        return {"rule": self.rule, "severity": self.severity.value, "detail": self.detail}


@dataclass(frozen=True)
class ValidationResult:
    smiles: str
    canonical_smiles: str | None
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        """True when no ERROR-level rule fired, i.e. a prediction may be issued."""
        return not any(f.severity is Severity.ERROR for f in self.findings)

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity is Severity.WARN)

    def to_dict(self) -> dict:
        return {
            "smiles": self.smiles,
            "canonical_smiles": self.canonical_smiles,
            "ok": self.ok,
            "findings": [f.to_dict() for f in self.findings],
        }


# Elements that appear in essentially all small-molecule ADMET training data.
# Anything outside this set means the graph featuriser is extrapolating over
# atom types it has barely or never seen.
DEFAULT_ALLOWED_ELEMENTS = frozenset(
    {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H", "B", "Si", "Se"}
)


@dataclass(frozen=True)
class ValidationPolicy:
    """Thresholds for the numeric checks.

    Defaults are placeholders only. Use :meth:`from_reference` to set them from
    the model's own training corpus, which is what makes them defensible.
    """

    allowed_elements: frozenset[str] = DEFAULT_ALLOWED_ELEMENTS
    min_heavy_atoms: int = 3
    max_heavy_atoms: int = 100
    min_mol_weight: float = 50.0
    max_mol_weight: float = 1000.0
    max_formal_charge: int = 2
    allow_multi_fragment: bool = False
    #: Provenance of the numeric thresholds, carried into the audit record.
    source: str = "package default (not derived from a training corpus)"

    @classmethod
    def from_reference(
        cls,
        smiles: Iterable[str],
        *,
        quantile: float = 0.995,
        source: str,
        allowed_elements: frozenset[str] | None = None,
    ) -> "ValidationPolicy":
        """Derive size and charge bounds from a reference corpus.

        ``quantile`` sets the two-sided coverage of the size bounds: with the
        default, inputs outside the central 99% of the training distribution are
        flagged. The element whitelist is taken as every element present in the
        reference set unless one is supplied.
        """
        smiles = list(smiles)
        heavy: list[int] = []
        weights: list[float] = []
        charges: list[int] = []
        seen_elements: set[str] = set()
        for smi in smiles:
            mol = mol_from_smiles(smi)
            if mol is None:
                continue
            heavy.append(mol.GetNumHeavyAtoms())
            weights.append(float(Chem.Descriptors.MolWt(mol)))
            charges.append(abs(Chem.GetFormalCharge(mol)))
            seen_elements.update(atom.GetSymbol() for atom in mol.GetAtoms())
        if not heavy:
            raise ValueError("reference corpus contained no parseable molecules")
        lo, hi = (1.0 - quantile) / 2.0, 1.0 - (1.0 - quantile) / 2.0
        return cls(
            allowed_elements=allowed_elements or frozenset(seen_elements),
            min_heavy_atoms=int(np.quantile(heavy, lo)),
            max_heavy_atoms=int(np.quantile(heavy, hi)),
            min_mol_weight=float(np.quantile(weights, lo)),
            max_mol_weight=float(np.quantile(weights, hi)),
            max_formal_charge=int(np.quantile(charges, hi)) if charges else 2,
            allow_multi_fragment=False,
            source=source,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["allowed_elements"] = sorted(self.allowed_elements)
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))

    @classmethod
    def load(cls, path: str | Path) -> "ValidationPolicy":
        d = json.loads(Path(path).read_text())
        d["allowed_elements"] = frozenset(d["allowed_elements"])
        return cls(**d)


def validate_smiles(smiles: str, policy: ValidationPolicy | None = None) -> ValidationResult:
    """Run every check against one SMILES string."""
    policy = policy or ValidationPolicy()
    findings: list[Finding] = []

    if not isinstance(smiles, str) or not smiles.strip():
        return ValidationResult(
            smiles=str(smiles),
            canonical_smiles=None,
            findings=(Finding("empty_input", Severity.ERROR, "input is empty or not a string"),),
        )

    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return ValidationResult(
            smiles=smiles,
            canonical_smiles=None,
            findings=(Finding("unparseable_smiles", Severity.ERROR, "RDKit could not parse the SMILES"),),
        )

    # Sanitisation is where valence errors, aromaticity failures and kekulisation
    # problems surface. A model will happily featurise an unsanitised graph, so
    # this has to be an explicit gate rather than a side effect.
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # noqa: BLE001 - RDKit raises several unrelated types
        return ValidationResult(
            smiles=smiles,
            canonical_smiles=None,
            findings=(Finding("sanitization_failed", Severity.ERROR, f"{type(exc).__name__}: {exc}"),),
        )

    canonical = Chem.MolToSmiles(mol)

    if mol.GetNumHeavyAtoms() == 0:
        findings.append(Finding("no_heavy_atoms", Severity.ERROR, "molecule has no heavy atoms"))

    frags = Chem.GetMolFrags(mol)
    if len(frags) > 1:
        sev = Severity.WARN if policy.allow_multi_fragment else Severity.ERROR
        findings.append(
            Finding(
                "multi_fragment",
                sev,
                f"{len(frags)} disconnected fragments (salt, mixture or co-crystal); "
                "the training corpus is single-component, so the model's input is ambiguous",
            )
        )

    heavy = mol.GetNumHeavyAtoms()
    if heavy < policy.min_heavy_atoms:
        findings.append(
            Finding("too_few_heavy_atoms", Severity.WARN, f"{heavy} heavy atoms < {policy.min_heavy_atoms}")
        )
    elif heavy > policy.max_heavy_atoms:
        findings.append(
            Finding("too_many_heavy_atoms", Severity.WARN, f"{heavy} heavy atoms > {policy.max_heavy_atoms}")
        )

    weight = float(Chem.Descriptors.MolWt(mol))
    if weight < policy.min_mol_weight:
        findings.append(Finding("mol_weight_below_range", Severity.WARN, f"MW {weight:.1f} < {policy.min_mol_weight:.1f}"))
    elif weight > policy.max_mol_weight:
        findings.append(Finding("mol_weight_above_range", Severity.WARN, f"MW {weight:.1f} > {policy.max_mol_weight:.1f}"))

    charge = Chem.GetFormalCharge(mol)
    if abs(charge) > policy.max_formal_charge:
        findings.append(
            Finding("formal_charge_out_of_range", Severity.WARN, f"net formal charge {charge:+d}")
        )

    off_whitelist = sorted({a.GetSymbol() for a in mol.GetAtoms()} - set(policy.allowed_elements))
    if off_whitelist:
        findings.append(
            Finding(
                "element_not_in_whitelist",
                Severity.ERROR,
                f"elements absent from the training corpus: {', '.join(off_whitelist)}",
            )
        )

    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        findings.append(
            Finding("dummy_atom", Severity.ERROR, "contains a dummy/wildcard atom (R-group or attachment point)")
        )

    radicals = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    if radicals:
        findings.append(Finding("radical_electrons", Severity.WARN, f"{radicals} radical electron(s)"))

    if "." in smiles and len(frags) == 1:
        findings.append(
            Finding("dot_in_single_fragment", Severity.WARN, "input contained '.' but parsed as one fragment")
        )

    if Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False):
        unassigned = [
            idx
            for idx, tag in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
            if tag == "?"
        ]
        if unassigned:
            findings.append(
                Finding(
                    "unassigned_stereocenter",
                    Severity.WARN,
                    f"{len(unassigned)} unassigned stereocentre(s); the prediction cannot be "
                    "stereospecific and the training labels may be for one enantiomer",
                )
            )

    return ValidationResult(smiles=smiles, canonical_smiles=canonical, findings=tuple(findings))


def validate_batch(
    smiles: Iterable[str], policy: ValidationPolicy | None = None
) -> list[ValidationResult]:
    policy = policy or ValidationPolicy()
    return [validate_smiles(s, policy) for s in smiles]


def summarise(results: Iterable[ValidationResult]) -> dict:
    """Counts per rule, for a batch-level report."""
    results = list(results)
    by_rule: dict[str, int] = {}
    for res in results:
        for finding in res.findings:
            key = f"{finding.severity.value}:{finding.rule}"
            by_rule[key] = by_rule.get(key, 0) + 1
    return {
        "n_inputs": len(results),
        "n_ok": sum(1 for r in results if r.ok),
        "n_rejected": sum(1 for r in results if not r.ok),
        "findings_by_rule": dict(sorted(by_rule.items())),
    }
