"""Audit trail from input molecule to prediction.

The question this answers is narrow and practical: if somebody asks, two years
from now, "where did this number come from", can it be answered from recorded
evidence rather than from someone's memory?

Each prediction emits one record containing:

* the input exactly as received, its canonical form, and a content hash of both;
* the validation findings and applicability-domain score attached to it;
* the identity of every model file that contributed, by SHA-256, not by name;
* the resolved versions of every package that can change a prediction;
* the code revision, container image digest and dataset manifest digest;
* the predicted values, and a hash over the whole record.

Records are written as newline-delimited JSON, one line per prediction, with a
per-run header. Each record carries the hash of the previous one, so removing or
editing a line in the middle breaks the chain and the break can be located.

What this does and does not establish is discussed in
``docs/CASE_STUDY.md``. In short: it establishes *what was computed*. It does
not establish that the computation was correct, that the model was fit for the
decision it fed, or that any regulatory expectation is met. This is engineering
evidence, not a compliance claim.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = "admet-assess/provenance/1"

#: Packages whose version can change a numeric prediction. Recording anything
#: less than this is insufficient: an RDKit featuriser change or a torch
#: numerics change moves predictions without touching the model file.
TRACKED_PACKAGES = (
    "admet_ai",
    "chemprop",
    "torch",
    "lightning",
    "rdkit",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _git_revision(repo_root: Path) -> dict[str, Any]:
    def run(args: list[str]) -> str | None:
        try:
            res = subprocess.run(
                args, cwd=repo_root, capture_output=True, text=True, timeout=10, check=False
            )
            return res.stdout.strip() if res.returncode == 0 else None
        except Exception:
            return None

    commit = run(["git", "rev-parse", "HEAD"])
    dirty = run(["git", "status", "--porcelain"])
    return {
        "commit": commit,
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        # A dirty working tree means the recorded commit does not describe the
        # code that ran. That has to be visible in the record, not hidden.
        "working_tree_clean": (dirty == "") if dirty is not None else None,
        "uncommitted_file_count": len([l for l in (dirty or "").splitlines() if l.strip()]) if dirty is not None else None,
    }


def _container_identity() -> dict[str, Any]:
    """Best-effort container identity.

    Honest about its limits: a container can only report the digest it was told
    at build time. ``IMAGE_DIGEST`` is set by the Dockerfile in this repo; if it
    is absent the record says so rather than guessing.
    """
    return {
        "image_digest_env": os.environ.get("IMAGE_DIGEST"),
        "image_tag_env": os.environ.get("IMAGE_TAG"),
        "in_container": Path("/.dockerenv").exists(),
        "hostname": socket.gethostname(),
    }


@dataclass
class ModelIdentity:
    """Identity of the model artefacts, by content rather than by path."""

    name: str
    files: dict[str, str] = field(default_factory=dict)  # relative path -> sha256
    ensemble_size: int = 0
    notes: str = ""

    @classmethod
    def from_directory(cls, name: str, directory: str | Path, pattern: str = "**/*.pt", notes: str = "") -> "ModelIdentity":
        directory = Path(directory)
        files = {
            str(p.relative_to(directory)): sha256_file(p)
            for p in sorted(directory.glob(pattern))
            if p.is_file()
        }
        return cls(name=name, files=files, ensemble_size=len(files), notes=notes)

    @property
    def digest(self) -> str:
        """One digest over the whole artefact set, order-independent."""
        payload = json.dumps(dict(sorted(self.files.items())), sort_keys=True)
        return sha256_text(payload)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "ensemble_size": self.ensemble_size,
            "files": self.files,
            "artefact_set_digest": self.digest,
            "notes": self.notes,
        }


class AuditTrail:
    """Append-only, hash-chained prediction log."""

    def __init__(
        self,
        path: str | Path,
        *,
        models: Sequence[ModelIdentity] = (),
        dataset_manifest: str | Path | None = None,
        policy: dict | None = None,
        repo_root: str | Path | None = None,
        run_label: str = "",
        extra: dict | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = str(uuid.uuid4())
        repo_root = Path(repo_root or Path(__file__).resolve().parents[2])

        self.header = {
            "schema": SCHEMA_VERSION,
            "record_type": "run_header",
            "run_id": self.run_id,
            "run_label": run_label,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "software": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "packages": _package_versions(),
            },
            "code": _git_revision(repo_root),
            "container": _container_identity(),
            "operator": {
                # Recorded because "who ran it" is always the next question.
                # This is the OS account, which is evidence of the process, not
                # an authenticated identity: see docs/CASE_STUDY.md.
                "os_user": _safe_user(),
            },
            "models": [m.to_dict() for m in models],
            "dataset_manifest": (
                {"path": str(dataset_manifest), "sha256": sha256_file(dataset_manifest)}
                if dataset_manifest and Path(dataset_manifest).exists()
                else None
            ),
            "validation_policy": policy,
            "extra": extra or {},
        }
        self._prev_hash = sha256_text(json.dumps(self.header, sort_keys=True))
        self.header["record_hash"] = self._prev_hash
        self._fh = self.path.open("a", encoding="utf-8")
        self._write(self.header)
        self._n = 0

    def _write(self, record: dict) -> None:
        self._fh.write(json.dumps(record, sort_keys=True) + "\n")
        self._fh.flush()

    def record_prediction(
        self,
        *,
        raw_input: str,
        canonical_smiles: str | None,
        predictions: dict[str, Any],
        validation: dict | None = None,
        applicability: dict | None = None,
        released: bool,
        release_reason: str,
    ) -> dict:
        """Append one prediction record and return it.

        ``released`` states whether the number was handed to the caller or
        withheld, and ``release_reason`` says why. A trail that only logs
        released predictions cannot answer "was anything suppressed", which is
        the question an auditor actually asks.
        """
        self._n += 1
        record = {
            "schema": SCHEMA_VERSION,
            "record_type": "prediction",
            "run_id": self.run_id,
            "sequence": self._n,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "input": {
                "raw": raw_input,
                "raw_sha256": sha256_text(raw_input),
                "canonical_smiles": canonical_smiles,
                "canonical_sha256": sha256_text(canonical_smiles) if canonical_smiles else None,
            },
            "validation": validation,
            "applicability_domain": applicability,
            "predictions": predictions,
            "released": released,
            "release_reason": release_reason,
            "previous_record_hash": self._prev_hash,
        }
        record["record_hash"] = sha256_text(json.dumps(record, sort_keys=True))
        self._prev_hash = record["record_hash"]
        self._write(record)
        return record

    def close(self, summary: dict | None = None) -> dict:
        footer = {
            "schema": SCHEMA_VERSION,
            "record_type": "run_footer",
            "run_id": self.run_id,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "n_prediction_records": self._n,
            "summary": summary or {},
            "previous_record_hash": self._prev_hash,
        }
        footer["record_hash"] = sha256_text(json.dumps(footer, sort_keys=True))
        self._write(footer)
        self._fh.close()
        return footer

    def __enter__(self) -> "AuditTrail":
        return self

    def __exit__(self, *exc: object) -> None:
        if not self._fh.closed:
            self.close()


def _safe_user() -> str | None:
    try:
        return getpass.getuser()
    except Exception:
        return None


def verify_trail(path: str | Path) -> dict:
    """Re-verify a trail: per-record hashes and the chain linking them.

    Returns a report rather than raising, because a broken trail still needs to
    be described: which record, and whether the break is a changed record or a
    removed one.
    """
    path = Path(path)
    records: list[dict] = []
    bad_hashes: list[int] = []
    broken_links: list[dict] = []

    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records.append(rec)
            stated = rec.get("record_hash")
            body = {k: v for k, v in rec.items() if k != "record_hash"}
            if sha256_text(json.dumps(body, sort_keys=True)) != stated:
                bad_hashes.append(line_no)

    prev = None
    for line_no, rec in enumerate(records, start=1):
        if rec.get("record_type") == "run_header":
            prev = rec.get("record_hash")
            continue
        if rec.get("previous_record_hash") != prev:
            broken_links.append(
                {
                    "line": line_no,
                    "sequence": rec.get("sequence"),
                    "expected_previous": prev,
                    "found_previous": rec.get("previous_record_hash"),
                }
            )
        prev = rec.get("record_hash")

    predictions = [r for r in records if r.get("record_type") == "prediction"]
    footer = next((r for r in records if r.get("record_type") == "run_footer"), None)
    count_matches = footer is None or footer.get("n_prediction_records") == len(predictions)

    return {
        "path": str(path),
        "n_records": len(records),
        "n_predictions": len(predictions),
        "records_with_bad_hash": bad_hashes,
        "broken_chain_links": broken_links,
        "footer_count_matches": count_matches,
        "intact": not bad_hashes and not broken_links and count_matches,
    }


def summarise_trail(path: str | Path) -> dict:
    """Operational summary of a trail: release rate and reasons."""
    reasons: dict[str, int] = {}
    released = withheld = 0
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("record_type") != "prediction":
                continue
            if rec.get("released"):
                released += 1
            else:
                withheld += 1
            key = rec.get("release_reason", "")
            reasons[key] = reasons.get(key, 0) + 1
    return {
        "released": released,
        "withheld": withheld,
        "release_rate": round(released / max(released + withheld, 1), 4),
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
    }
