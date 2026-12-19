"""Shared cheminformatics helpers: canonicalisation, fingerprints, descriptors.

Everything in this module is deterministic and version-sensitive, so the RDKit
version is recorded by :mod:`admet_assess.provenance` alongside any output that
depends on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

#: Morgan (ECFP4-equivalent) generator. radius=2, 2048 bits is the de-facto
#: default for ADMET similarity work and matches what TDC's scaffold utilities
#: and most published applicability-domain analyses use.
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

#: Descriptor panel used for drift monitoring. Deliberately small, cheap and
#: interpretable: a reviewer can reason about each one.
DRIFT_DESCRIPTORS: tuple[str, ...] = (
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
    "NumAromaticRings",
    "HeavyAtomCount",
    "NumSaturatedRings",
    "qed",
)

_DESCRIPTOR_FUNCS = {name: func for name, func in Descriptors.descList if name in DRIFT_DESCRIPTORS}
_MISSING = tuple(sorted(set(DRIFT_DESCRIPTORS) - set(_DESCRIPTOR_FUNCS)))
if _MISSING:  # pragma: no cover - guards against an RDKit rename
    raise ImportError(f"RDKit descriptors not found: {_MISSING}")


def mol_from_smiles(smiles: str) -> Chem.Mol | None:
    """Parse a SMILES string, returning ``None`` if RDKit rejects it."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles)


def canonical_smiles(smiles: str) -> str | None:
    """Return RDKit's canonical SMILES, or ``None`` for an unparseable input."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def inchikey(smiles: str) -> str | None:
    """Full InChIKey. Distinguishes stereoisomers and tautomer-as-drawn."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToInchiKey(mol)


def inchikey_skeleton(smiles: str) -> str | None:
    """First block of the InChIKey: the connectivity layer only.

    Two molecules sharing this block are the same heavy-atom graph and differ
    at most in stereochemistry, isotopes or protonation. For leakage auditing
    this is the right granularity: a model cannot meaningfully be credited with
    generalising from (R)-X to (S)-X.
    """
    key = inchikey(smiles)
    if key is None:
        return None
    return key.split("-")[0]


def parent_smiles(smiles: str) -> str | None:
    """Largest covalent fragment, uncharged and desalted.

    Used to detect duplicates that differ only by counter-ion or salt form,
    which is the most common form of silent duplication in ADMET datasets.
    """
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        parent = rdMolStandardize.ChargeParent(mol)
    except Exception:
        return None
    if parent is None:
        return None
    return Chem.MolToSmiles(parent)


def morgan_fingerprint(smiles: str) -> np.ndarray | None:
    """2048-bit ECFP4 as a uint8 vector, or ``None`` if unparseable."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    fp = _MORGAN.GetFingerprintAsNumPy(mol)
    return fp.astype(np.uint8)


def morgan_matrix(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Fingerprint a list of SMILES.

    Returns ``(matrix, valid_index)`` where ``matrix`` has one row per
    *parseable* SMILES and ``valid_index`` holds the positions in the input
    that those rows correspond to. Unparseable inputs are dropped rather than
    silently zero-filled, because an all-zero fingerprint is indistinguishable
    from a real (if unusual) molecule downstream.
    """
    rows: list[np.ndarray] = []
    kept: list[int] = []
    for i, smi in enumerate(smiles_list):
        fp = morgan_fingerprint(smi)
        if fp is not None:
            rows.append(fp)
            kept.append(i)
    if not rows:
        return np.zeros((0, 2048), dtype=np.uint8), np.zeros(0, dtype=int)
    return np.vstack(rows), np.asarray(kept, dtype=int)


def tanimoto_matrix(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Dense Tanimoto similarity between two binary fingerprint matrices.

    ``query`` is ``(n, bits)`` and ``reference`` is ``(m, bits)``; the result is
    ``(n, m)`` float32. Computed as ``|A & B| / (|A| + |B| - |A & B|)`` via a
    single matrix product, which is ~100x faster than looping RDKit's
    BulkTanimotoSimilarity for the matrix sizes used here.
    """
    q = query.astype(np.float32)
    r = reference.astype(np.float32)
    inter = q @ r.T
    q_pop = q.sum(axis=1, keepdims=True)
    r_pop = r.sum(axis=1, keepdims=True).T
    union = q_pop + r_pop - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    return sim.astype(np.float32)


def max_tanimoto_to_reference(
    query: np.ndarray, reference: np.ndarray, block: int = 512
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour Tanimoto of each query row against ``reference``.

    Returns ``(max_similarity, argmax_index)``. Blocked so that memory stays
    bounded for large reference sets.
    """
    if len(query) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=int)
    if len(reference) == 0:
        return np.zeros(len(query), dtype=np.float32), np.full(len(query), -1, dtype=int)
    best = np.empty(len(query), dtype=np.float32)
    best_idx = np.empty(len(query), dtype=int)
    for start in range(0, len(query), block):
        stop = min(start + block, len(query))
        sim = tanimoto_matrix(query[start:stop], reference)
        best_idx[start:stop] = sim.argmax(axis=1)
        best[start:stop] = sim[np.arange(stop - start), best_idx[start:stop]]
    return best, best_idx


class PreparedReference:
    """A fingerprint matrix pre-converted for repeated similarity queries.

    Converting a large uint8 reference matrix to float32 on every call dominates
    the cost of scoring, so it is done once here. For an 85k-molecule corpus the
    float32 copy is ~700 MB, which is the price of answering a query in
    milliseconds instead of seconds.
    """

    __slots__ = ("matrix", "popcount", "n")

    def __init__(self, reference: np.ndarray) -> None:
        self.matrix = reference.astype(np.float32)
        self.popcount = self.matrix.sum(axis=1, keepdims=True).T
        self.n = len(reference)

    def similarity(self, query: np.ndarray) -> np.ndarray:
        q = query.astype(np.float32)
        inter = q @ self.matrix.T
        union = q.sum(axis=1, keepdims=True) + self.popcount - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def knn_mean_tanimoto_prepared(
    query: np.ndarray, reference: PreparedReference, k: int = 5, block: int = 256
) -> np.ndarray:
    """:func:`knn_mean_tanimoto` against a :class:`PreparedReference`."""
    if len(query) == 0:
        return np.zeros(0, dtype=np.float32)
    if reference.n == 0:
        return np.zeros(len(query), dtype=np.float32)
    k = min(k, reference.n)
    out = np.empty(len(query), dtype=np.float32)
    for start in range(0, len(query), block):
        stop = min(start + block, len(query))
        sim = reference.similarity(query[start:stop])
        part = np.partition(sim, -k, axis=1)[:, -k:]
        out[start:stop] = part.mean(axis=1)
    return out


def knn_mean_tanimoto(query: np.ndarray, reference: np.ndarray, k: int = 5, block: int = 512) -> np.ndarray:
    """Mean Tanimoto similarity to the ``k`` nearest reference molecules.

    This is the applicability-domain score used in :mod:`admet_assess.applicability`.
    Averaging over k neighbours rather than taking the single nearest makes the
    score much less sensitive to one lucky near-duplicate in the training set.
    """
    if len(query) == 0:
        return np.zeros(0, dtype=np.float32)
    if len(reference) == 0:
        return np.zeros(len(query), dtype=np.float32)
    k = min(k, len(reference))
    out = np.empty(len(query), dtype=np.float32)
    for start in range(0, len(query), block):
        stop = min(start + block, len(query))
        sim = tanimoto_matrix(query[start:stop], reference)
        part = np.partition(sim, -k, axis=1)[:, -k:]
        out[start:stop] = part.mean(axis=1)
    return out


@dataclass(frozen=True)
class DescriptorPanel:
    """Descriptor matrix plus the names of its columns, in a fixed order."""

    names: tuple[str, ...]
    values: np.ndarray  # (n, len(names)) float64, NaN where a descriptor failed
    valid_index: np.ndarray  # positions in the original input


def descriptor_panel(smiles_list: list[str]) -> DescriptorPanel:
    """Compute :data:`DRIFT_DESCRIPTORS` for each parseable SMILES."""
    names = DRIFT_DESCRIPTORS
    rows: list[list[float]] = []
    kept: list[int] = []
    for i, smi in enumerate(smiles_list):
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        row = []
        for name in names:
            try:
                row.append(float(_DESCRIPTOR_FUNCS[name](mol)))
            except Exception:
                row.append(float("nan"))
        rows.append(row)
        kept.append(i)
    values = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(names)))
    return DescriptorPanel(names=names, values=values, valid_index=np.asarray(kept, dtype=int))


def bemis_murcko_scaffold(smiles: str, include_chirality: bool = False) -> str | None:
    """Bemis-Murcko scaffold SMILES, as used by scaffold splitting."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        return AllChem.MurckoDecompose(mol) and Chem.MolToSmiles(AllChem.MurckoDecompose(mol))
    except Exception:
        return None


def num_fragments(smiles: str) -> int:
    """Number of disconnected covalent fragments (salts, mixtures, co-crystals)."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return 0
    return len(Chem.GetMolFrags(mol))


def formal_charge(smiles: str) -> int | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.GetFormalCharge(mol)


def heavy_atom_count(smiles: str) -> int | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return mol.GetNumHeavyAtoms()


def elements(smiles: str) -> set[str] | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return {atom.GetSymbol() for atom in mol.GetAtoms()}


def mol_weight(smiles: str) -> float | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return float(rdMolDescriptors.CalcExactMolWt(mol))
