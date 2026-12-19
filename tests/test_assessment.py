"""Tests for the assessment package.

These are the tests that matter for a monitoring layer: that each guard fires on
the input it is supposed to fire on, that none of them fires on ordinary drug-like
input, that the audit trail detects tampering, and that the persisted artefacts
round-trip. A monitoring layer that is not itself tested is decoration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from admet_assess.applicability import ApplicabilityDomain
from admet_assess.chem import (
    canonical_smiles,
    inchikey_skeleton,
    max_tanimoto_to_reference,
    morgan_matrix,
    parent_smiles,
    tanimoto_matrix,
)
from admet_assess.drift import DriftMonitor
from admet_assess.provenance import (
    AuditTrail,
    ModelIdentity,
    sha256_text,
    summarise_trail,
    verify_trail,
)
from admet_assess.service import GuardedADMETService
from admet_assess.validation import (
    DEFAULT_ALLOWED_ELEMENTS,
    Severity,
    ValidationPolicy,
    validate_smiles,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"


# --------------------------------------------------------------- chemistry


def test_canonicalisation_is_input_form_independent():
    assert canonical_smiles("OC(=O)c1ccccc1OC(C)=O") == canonical_smiles(ASPIRIN)


def test_canonicalisation_rejects_nonsense():
    assert canonical_smiles("not_a_smiles") is None
    assert canonical_smiles("") is None


def test_skeleton_key_ignores_stereochemistry():
    assert inchikey_skeleton("C[C@H](N)C(=O)O") == inchikey_skeleton("C[C@@H](N)C(=O)O")


def test_skeleton_key_distinguishes_different_molecules():
    assert inchikey_skeleton(ASPIRIN) != inchikey_skeleton(CAFFEINE)


def test_parent_strips_counter_ion():
    assert parent_smiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]") == canonical_smiles(ASPIRIN)


def test_tanimoto_self_similarity_is_one():
    fps, _ = morgan_matrix([ASPIRIN, CAFFEINE])
    sim = tanimoto_matrix(fps, fps)
    assert np.allclose(np.diag(sim), 1.0)
    assert sim[0, 1] < 0.5


def test_max_tanimoto_finds_the_identical_molecule():
    query, _ = morgan_matrix([CAFFEINE])
    reference, _ = morgan_matrix([ASPIRIN, IBUPROFEN, CAFFEINE])
    best, idx = max_tanimoto_to_reference(query, reference)
    assert best[0] == pytest.approx(1.0)
    assert idx[0] == 2


# -------------------------------------------------------------- validation


def test_drug_like_input_passes_cleanly():
    result = validate_smiles(ASPIRIN)
    assert result.ok
    assert result.errors == ()


@pytest.mark.parametrize(
    "smiles,rule",
    [
        ("", "empty_input"),
        ("not_a_smiles", "unparseable_smiles"),
        ("C(C)(C)(C)(C)C", "sanitization_failed"),
        ("CCO.CC(=O)O", "multi_fragment"),
        ("c1ccccc1[*:1]", "dummy_atom"),
        ("[Pt](Cl)(Cl)([NH3])[NH3]", "element_not_in_whitelist"),
    ],
)
def test_bad_input_is_rejected_with_the_right_rule(smiles, rule):
    result = validate_smiles(smiles)
    assert not result.ok, f"{smiles} should have been rejected"
    assert rule in {f.rule for f in result.findings}


def test_size_bounds_warn_but_do_not_reject():
    policy = ValidationPolicy(min_heavy_atoms=5, max_heavy_atoms=10)
    result = validate_smiles("CCCCCCCCCCCCCCCCCCCC", policy)
    assert result.ok
    assert "too_many_heavy_atoms" in {f.rule for f in result.warnings}


def test_unassigned_stereocentre_is_flagged():
    result = validate_smiles("CC(N)C(=O)O")
    assert result.ok
    assert "unassigned_stereocenter" in {f.rule for f in result.warnings}


def test_policy_from_reference_uses_the_corpus():
    corpus = [ASPIRIN, CAFFEINE, IBUPROFEN, PARACETAMOL] * 30
    policy = ValidationPolicy.from_reference(
        corpus, allowed_elements=DEFAULT_ALLOWED_ELEMENTS, source="unit test"
    )
    assert policy.source == "unit test"
    assert 5 <= policy.min_heavy_atoms <= policy.max_heavy_atoms <= 40


def test_policy_round_trips(tmp_path: Path):
    policy = ValidationPolicy(max_heavy_atoms=42, source="unit test")
    policy.save(tmp_path / "p.json")
    assert ValidationPolicy.load(tmp_path / "p.json") == policy


def test_severity_split_is_explicit():
    result = validate_smiles("CCO.CC(=O)O")
    assert any(f.severity is Severity.ERROR for f in result.findings)


# ------------------------------------------------------- applicability domain


def _reference_corpus(n: int = 300) -> list[str]:
    """A synthetic but chemically valid corpus: substituted benzamides."""
    out = []
    for i in range(n):
        chain = "C" * (1 + i % 6)
        out.append(f"{chain}NC(=O)c1ccc(cc1)" + ("O" if i % 2 else "F"))
    return out


def test_domain_flags_a_molecule_unlike_the_corpus():
    domain = ApplicabilityDomain(k=5, flag_percentile=5.0).fit(_reference_corpus(), seed=0)
    inside = domain.score(["CCNC(=O)c1ccc(O)cc1"])[0]
    outside = domain.score(["[Se]=[Se]C1CCCCC1C2CCCCC2CCCCCCCCCCCCCCCCCC"])[0]
    assert inside.knn_similarity > outside.knn_similarity
    assert not outside.in_domain
    assert outside.reasons


def test_domain_reports_unparseable_as_out_of_domain():
    domain = ApplicabilityDomain().fit(_reference_corpus(), seed=0)
    score = domain.score(["not_a_smiles"])[0]
    assert not score.in_domain
    assert score.knn_similarity is None


def test_domain_round_trips(tmp_path: Path):
    domain = ApplicabilityDomain(k=3, flag_percentile=10.0).fit(_reference_corpus(), seed=1)
    probe = ["CCNC(=O)c1ccc(O)cc1", "CCCCCCCCCCCCCCCCCC"]
    before = [s.to_dict() for s in domain.score(probe)]
    domain.save(tmp_path / "ad.npz")
    reloaded = ApplicabilityDomain.load(tmp_path / "ad.npz")
    after = [s.to_dict() for s in reloaded.score(probe)]
    assert before == after


def test_domain_needs_enough_reference_molecules():
    with pytest.raises(ValueError):
        ApplicabilityDomain().fit([ASPIRIN, CAFFEINE])


# --------------------------------------------------------------------- drift


def test_no_drift_between_two_samples_of_one_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    monitor = DriftMonitor().fit_features({"x": ref})
    drifts = monitor.compare_features({"x": rng.normal(0, 1, 2000)})
    assert drifts[0].verdict == "stable"


def test_shifted_distribution_is_called_significant():
    rng = np.random.default_rng(0)
    monitor = DriftMonitor().fit_features({"x": rng.normal(0, 1, 5000)})
    drifts = monitor.compare_features({"x": rng.normal(3, 1, 2000)})
    assert drifts[0].verdict == "significant"
    assert drifts[0].psi > 0.25


def test_drift_on_molecules_detects_a_change_of_chemistry():
    monitor = DriftMonitor().fit_molecules(_reference_corpus(400))
    peptide = "NCC(=O)N[C@@H](C)C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CCCCN)C(=O)O"
    drifts = monitor.compare_molecules([peptide] * 60)
    assert monitor.report(drifts)["overall"] == "significant"


def test_drift_monitor_round_trips(tmp_path: Path):
    rng = np.random.default_rng(3)
    monitor = DriftMonitor().fit_features({"x": rng.normal(0, 1, 1000)})
    batch = {"x": rng.normal(0.4, 1, 500)}
    before = [d.to_dict() for d in monitor.compare_features(batch)]
    monitor.save(tmp_path / "d.npz")
    after = [d.to_dict() for d in DriftMonitor.load(tmp_path / "d.npz").compare_features(batch)]
    assert before == after


# ---------------------------------------------------------------- provenance


def test_model_identity_digest_tracks_content(tmp_path: Path):
    d = tmp_path / "models"
    d.mkdir()
    (d / "a.pt").write_bytes(b"weights-a")
    first = ModelIdentity.from_directory("m", d).digest
    (d / "a.pt").write_bytes(b"weights-b")
    assert ModelIdentity.from_directory("m", d).digest != first


def test_trail_is_intact_and_verifies(tmp_path: Path):
    path = tmp_path / "trail.jsonl"
    with AuditTrail(path, run_label="unit test") as trail:
        for i in range(5):
            trail.record_prediction(
                raw_input=ASPIRIN,
                canonical_smiles=canonical_smiles(ASPIRIN),
                predictions={"BBB_Martins": 0.1 * i},
                released=True,
                release_reason="released",
            )
    report = verify_trail(path)
    assert report["intact"]
    assert report["n_predictions"] == 5


def test_trail_detects_an_edited_record(tmp_path: Path):
    path = tmp_path / "trail.jsonl"
    with AuditTrail(path) as trail:
        for i in range(3):
            trail.record_prediction(
                raw_input=ASPIRIN,
                canonical_smiles=ASPIRIN,
                predictions={"x": float(i)},
                released=True,
                release_reason="released",
            )
    lines = path.read_text().splitlines()
    rec = json.loads(lines[2])
    rec["predictions"]["x"] = 99.0
    lines[2] = json.dumps(rec, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")

    report = verify_trail(path)
    assert not report["intact"]
    assert 3 in report["records_with_bad_hash"]


def test_trail_detects_a_removed_record(tmp_path: Path):
    path = tmp_path / "trail.jsonl"
    with AuditTrail(path) as trail:
        for i in range(4):
            trail.record_prediction(
                raw_input=ASPIRIN,
                canonical_smiles=ASPIRIN,
                predictions={"x": float(i)},
                released=True,
                release_reason="released",
            )
    lines = path.read_text().splitlines()
    del lines[2]
    path.write_text("\n".join(lines) + "\n")

    report = verify_trail(path)
    assert not report["intact"]
    assert report["broken_chain_links"]


def test_trail_records_withheld_predictions(tmp_path: Path):
    path = tmp_path / "trail.jsonl"
    with AuditTrail(path) as trail:
        trail.record_prediction(
            raw_input="not_a_smiles",
            canonical_smiles=None,
            predictions={},
            released=False,
            release_reason="rejected by input validation: unparseable_smiles",
        )
        trail.record_prediction(
            raw_input=ASPIRIN,
            canonical_smiles=ASPIRIN,
            predictions={"x": 1.0},
            released=True,
            release_reason="released",
        )
    summary = summarise_trail(path)
    assert summary["released"] == 1 and summary["withheld"] == 1
    assert summary["release_rate"] == 0.5


def test_sha256_text_is_stable():
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_text("abc") != sha256_text("abd")


# ------------------------------------------------------------------ service


def _fake_predict(smiles):
    import pandas as pd

    return pd.DataFrame({"BBB_Martins": [0.5] * len(smiles)}, index=list(smiles))


def test_service_withholds_invalid_input_and_records_it(tmp_path: Path):
    service = GuardedADMETService(
        _fake_predict,
        policy=ValidationPolicy(),
        audit_path=tmp_path / "t.jsonl",
        endpoints=["BBB_Martins"],
    )
    results = service.predict([ASPIRIN, "not_a_smiles", "CCO.CC(=O)O"])
    service.close()

    assert [r.released for r in results] == [True, False, False]
    assert results[0].predictions == {"BBB_Martins": 0.5}
    assert verify_trail(tmp_path / "t.jsonl")["n_predictions"] == 3
    assert summarise_trail(tmp_path / "t.jsonl")["withheld"] == 2


def test_service_flags_out_of_domain_but_still_releases(tmp_path: Path):
    domain = ApplicabilityDomain(flag_percentile=5.0).fit(_reference_corpus(), seed=0)
    service = GuardedADMETService(
        _fake_predict,
        policy=ValidationPolicy(),
        domain=domain,
        audit_path=tmp_path / "t.jsonl",
        endpoints=["BBB_Martins"],
    )
    results = service.predict(["CCNC(=O)c1ccc(O)cc1", "CCCCCCCCCCCCCCCCCCCCCC"])
    service.close()

    assert all(r.released for r in results)
    assert results[1].domain is not None and not results[1].domain.in_domain
    assert "out-of-domain" in results[1].reason


def test_service_surfaces_a_missing_model_output(tmp_path: Path):
    def _drops_everything(smiles):
        import pandas as pd

        return pd.DataFrame({"BBB_Martins": []}, index=[])

    service = GuardedADMETService(
        _drops_everything, policy=ValidationPolicy(), audit_path=tmp_path / "t.jsonl"
    )
    results = service.predict([ASPIRIN])
    service.close()
    assert not results[0].released
    assert "no prediction" in results[0].reason
