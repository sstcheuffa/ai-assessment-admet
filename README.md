# A reproducibility and operations assessment of ADMET-AI v2

This repository contains an independent, self-funded assessment of a widely used
open ADMET prediction model, plus the operational layer a regulated deployment of
that model would need and does not come with.

**Model under assessment:** [ADMET-AI](https://github.com/swansonk14/admet_ai) v2,
commit `c65bf0418e19c65d7228f9e40da5d0152aade756` — Chemprop multitask models
trained on the Therapeutics Data Commons ADMET datasets
([Swanson et al., *Bioinformatics* 40(7):btae416, 2024](https://doi.org/10.1093/bioinformatics/btae416)).
ADMET-AI is MIT licensed, actively maintained, and one of the stronger entries on the
TDC ADMET leaderboard. It was chosen because it is good, not because it is weak:
the interesting failures in applied ML are the ones that survive peer review.

**Nothing here is a compliance claim.** This is an engineering assessment. It does
not state, imply or assess whether any artefact meets GxP, 21 CFR Part 11, EMA or
ICH expectations, and it is not a legal opinion. Where a regulatory question is
adjacent, the document says what evidence exists and what a reviewer would still
have to ask for.

The write-up is in [`docs/CASE_STUDY.md`](docs/CASE_STUDY.md), and as a published
page at <https://claude.ai/artifact/9nLQ8MLxxPpuRGRD9QkX6L> (the same text, built
from `docs/case-study.html`). Every number in it comes from a run in this
repository; `results/` holds the raw output of those runs.

## What was done

| | Question | Where |
|---|---|---|
| 1 | Does the published pipeline reproduce from pinned sources? | `Dockerfile`, `pipelines/01`, `pipelines/09` |
| 2 | Do the accuracy figures the model ships describe a held-out evaluation? | `pipelines/06` |
| 3 | Is there train/test leakage, duplication or label conflict in the benchmark? | `pipelines/02`, `pipelines/03` |
| 4 | How much of the headline metric is the split rather than the model? | `pipelines/04`, `pipelines/07` |
| 5 | Would a deployment notice an out-of-domain molecule? | `src/admet_assess/applicability.py`, `pipelines/05`, `pipelines/08` |
| 6 | Would it notice the chemistry changing under it? | `src/admet_assess/drift.py` |
| 7 | Can a prediction be traced back to its inputs, weights and code? | `src/admet_assess/provenance.py` |

## Layout

```
src/admet_assess/      the operational layer (importable, tested)
  chem.py              canonicalisation, fingerprints, descriptors
  validation.py        input validation with error/warning severity
  applicability.py     applicability domain, calibrated on the training corpus
  drift.py             PSI and KS drift detection against a stored reference
  provenance.py        hash-chained audit trail, with verification
  service.py           the guarded prediction path that ties the above together
pipelines/             the assessment runs, numbered in execution order
results/               their output, committed
docs/CASE_STUDY.md     the write-up
tests/                 36 tests, run with `pytest`
```

## Running it

Two images, because PyTDC and chemprop cannot share an environment — a constraint
inherited from ADMET-AI itself, whose own documentation tells you to keep a
separate environment just to download the data.

```bash
docker build --target data  -t admet-assess:data  .
docker build --target model -t admet-assess:model .

# 1. fetch and materialise the TDC benchmark splits (data image)
docker run --rm -v "$PWD/data:/opt/assess/data" admet-assess:data

# 2. everything else (model image)
docker run --rm -v "$PWD:/opt/assess" admet-assess:model python -m pytest -q tests
docker run --rm -v "$PWD:/opt/assess" admet-assess:model \
    python pipelines/02_leakage_audit.py
docker run --rm -v "$PWD:/opt/assess" admet-assess:model \
    python pipelines/09_determinism_check.py --out results/determinism_container.json
```

If your network intercepts TLS, put the proxy's PEM bundle in `ca/` and pass
`--build-arg EXTRA_CA_BUNDLE=<filename>`; see `ca/README.md`.

`pipelines/04_train_panel.py` retrains 160 Chemprop models and is the only
expensive step (a few hours on four CPU cores). It is resumable: finished runs are
skipped, so it can be worked through in chunks.

## Reproducibility status of this assessment

Honestly stated, because an assessment that is not itself reproducible is worth
little:

* **Pinned and verified.** All Python dependencies are pinned to exact versions
  (`requirements/`), ADMET-AI to a commit, and the model weights travel inside
  that commit. Predictions on a fixed 10-molecule probe produce an identical
  SHA-256 in the host virtualenv and in the container
  (`results/determinism_host.json`, `results/determinism_container.json`).
* **Not pinned.** The base images are referenced by tag, not digest — see the
  comment in the `Dockerfile` for why, and what to do about it in a real
  deployment. The TDC datasets are pinned only by the checksums recorded in
  `data/tdc_group/manifest.json`; TDC itself has no content-addressed release.
* **Environment-specific.** The runs reported here were executed on 4 CPU cores
  with no GPU. Training on a GPU will not reproduce these checkpoints
  bit-for-bit, and nothing in this repository claims it would.

## Licence and attribution

Code in this repository: MIT. It depends on and analyses ADMET-AI (MIT) and the
Therapeutics Data Commons datasets, each of which carries its own licence and
citation requirements; see `docs/CASE_STUDY.md` for the citations.
