# A reproducibility and operations assessment of ADMET-AI v2

An independent, self-funded engineering assessment of a widely used open ADMET
prediction model — what its published accuracy figures actually measure, what a
deployment of it would and would not notice, and the operational layer it does not
ship with. Every number below was produced by a run in this repository; `results/`
holds the raw output.

**Model under assessment:** [ADMET-AI](https://github.com/swansonk14/admet_ai) v2,
commit `c65bf0418e19c65d7228f9e40da5d0152aade756` — Chemprop multitask models
trained on the Therapeutics Data Commons ADMET datasets
([Swanson et al., *Bioinformatics* 40(7):btae416, 2024](https://doi.org/10.1093/bioinformatics/btae416)).
It was chosen because it is one of the stronger open models in this space — MIT
licensed, actively maintained, well cited — not because it is weak. The
interesting failures in applied ML are the ones that survive peer review.

## What the assessment found

| | Finding | Evidence |
|---|---|---|
| 1 | **The accuracy figures ADMET-AI ships in its package and shows in its web UI are not held-out numbers.** They come from chemprop's default *random* 80/10/10 split, not the scaffold split the TDC leaderboard uses. Re-scoring the distributed checkpoints on TDC's official test molecules moves the figure in the optimistic direction in **all 22 datasets without exception** (BBB AUROC 0.950 vs a shipped 0.900; Caco-2 R² 0.848 vs 0.707) — those molecules were in the training corpus. The re-score is more optimistic than the authors' own best published figure &mdash; their 5-model ensemble &mdash; on all 22 datasets too. | `results/shipped_model_eval.json`, `results/authors_reported_comparison.json` |
| 2 | **TDC's splits are clean; its datasets are not.** Zero exact duplicates cross the train/test boundary in any of the 22 sets. But 63.7% of PPBR_AZ's test rows are repeat measurements of the same molecule, every duplicate group disagrees with itself, and the widest disagreement is 62.8 percentage points — a hard ceiling of R² ≈ 0.91 on that endpoint for any structure-based model. | `results/leakage/`, `results/label_noise.json` |
| 3 | **Inference is bit-for-bit reproducible; training provenance is not.** Predictions on a fixed probe hash identically in a host virtualenv and in the container. Base images are tag-pinned, the upstream datasets have no content-addressed release, and the paper describes a different model version than the one you can install. | `results/determinism_{host,container}.json` |
| 4 | **The split explains part of finding 1, but not most of it.** Under a controlled comparison — same data, same architecture, only the split changed, 160 models retrained — random splitting buys a mean of +0.026 AUROC and +0.074 Spearman, not the +0.05 to +0.20 of finding 1. Two endpoints are worse than they look: Bioavailability_Ma scores AUROC **0.462** under the honest protocol, below chance, consistently across five seeds. | `results/panel_results.json` |
| 5 | **A similarity-only applicability domain would have missed every out-of-domain molecule that mattered.** Of 120 peptides fed to the model, zero were refused by input validation and **zero were flagged on fingerprint similarity** — but 112 were caught in descriptor space. The model returned confident numbers for all 120. | `results/monitoring_demo.json`, `results/domain_breakdown.json` |
| 6 | **The audit trail answers "where did this number come from" and not "was the process under control."** It is tamper-evident, not tamper-proof; it records an OS account, not an authenticated person; and nothing in it is validated in the sense this industry means by that word. | `results/audit/*.jsonl` |

There is also a methodological aside that applies to every TDC leaderboard entry:
the quoted ± is **5.3× smaller** than the seed-to-seed variation once the test set
is allowed to vary, because TDC holds the test set fixed across all five seeds. It
is not the uncertainty on the number.

The full write-up, with the per-dataset tables and the reasoning behind each
finding, is in **[`docs/CASE_STUDY.md`](docs/CASE_STUDY.md)**, and reads as a page
at **<https://sstcheuffa.github.io/ai-assessment-admet/>** (the same text, served
from `docs/index.html`).

A one-page question sheet drawn from these findings, for lab scientists evaluating
any in silico ADMET vendor, is at
**<https://sstcheuffa.github.io/ai-assessment-admet/vendor-questions.html>**
(`docs/vendor-questions.html`, prints on one A4 or Letter page).

**Nothing here is a compliance claim.** This is an engineering assessment. It does
not state, imply or assess whether any artefact meets GxP, 21 CFR Part 11, EMA or
ICH expectations, and it is not a legal opinion. Where a regulatory question is
adjacent, the write-up says what evidence exists and what a reviewer would still
have to ask for.

## What is in here

```
src/admet_assess/      the operational layer ADMET-AI does not ship (importable, tested)
  chem.py              canonicalisation, fingerprints, descriptors
  validation.py        input validation, error/warning severity split
  applicability.py     applicability domain, calibrated on the training corpus
  drift.py             PSI and KS drift detection against a stored reference
  provenance.py        hash-chained audit trail, with verification
  service.py           the guarded prediction path that ties the above together
pipelines/             the assessment runs, numbered in execution order
results/               their output, committed
docs/CASE_STUDY.md     the write-up
tests/                 36 tests, run with `pytest`
Dockerfile             the two environments the runs were executed in
```

The thresholds in `applicability.py` are **calibrated, not chosen**: a held-out
sample of ADMET-AI's own training corpus (52,655 usable molecules) is scored
against the rest, and a flag fires below that sample's 5th percentile. A flag
therefore means "more novel than 95% of the model's own training data", which is a
statement a reviewer can check.

## Reproducing each finding

Two images, because PyTDC and chemprop cannot share an environment — a constraint
inherited from ADMET-AI itself, whose own documentation tells you to keep a
separate environment just to download the data.

```bash
docker build --target data  -t admet-assess:data  .
docker build --target model -t admet-assess:model .

# fetch and materialise the TDC benchmark splits, with checksums (data image)
docker run --rm -v "$PWD/data:/opt/assess/data" admet-assess:data
```

Everything after that runs in the model image. With
`R="docker run --rm -v $PWD:/opt/assess admet-assess:model"`:

| Finding | Command |
|---|---|
| — (tests) | `$R python -m pytest -q tests` |
| 1 | `$R python pipelines/06_eval_shipped_model.py --shipped-table <admet_ai>/resources/data/admet.csv` |
| 1 | the comparison against the authors' reported figures needs the data image: `docker run --rm -v "$PWD:/opt/assess" --entrypoint python admet-assess:data pipelines/11_compare_authors_reported.py --workbook results/TDC_ADMET_Results.xlsx` (download the workbook first; the URL is in the script's docstring) |
| 2 | `$R python pipelines/02_leakage_audit.py` then `$R python pipelines/03_label_noise.py` |
| 3 | `$R python pipelines/09_determinism_check.py --out results/determinism_container.json` |
| 4 | `$R python pipelines/04_train_panel.py` then `$R python pipelines/07_aggregate_panel.py` |
| 5 | `$R python pipelines/05_fit_monitoring.py`, then `08_monitoring_demo.py --drugbank <...> --model-dir <...>`, then `10_domain_breakdown.py` |
| 6 | produced as a side effect of finding 5; verify with `verify_trail()` in `src/admet_assess/provenance.py` |

`pipelines/04_train_panel.py` retrains 160 Chemprop models and is the only
expensive step (a few hours on four CPU cores). It is resumable: finished runs are
skipped, so it can be worked through in chunks, and `--datasets` / `--arms` narrow
it.

If your network intercepts TLS, put the proxy's PEM bundle in `ca/` and pass
`--build-arg EXTRA_CA_BUNDLE=<filename>`; see `ca/README.md`.

## Reproducibility status of this assessment

Stated plainly, because an assessment that is not itself reproducible is worth
little:

* **Pinned and verified.** All Python dependencies are pinned to exact versions
  (`requirements/`), ADMET-AI to a commit, and the model weights travel inside
  that commit. Predictions on a fixed 10-molecule probe produce an identical
  SHA-256 in the host virtualenv and in the container
  (`results/determinism_host.json`, `results/determinism_container.json`).
* **Not pinned.** The base images are referenced by tag, not digest — see the
  comment in the `Dockerfile` for why a digest was not invented, and what to do
  about it in a real deployment. The TDC datasets are pinned only by the checksums
  recorded in `data/tdc_group/manifest.json`; TDC itself has no content-addressed
  release.
* **Environment-specific.** These runs were executed on 4 CPU cores with no GPU.
  Training on a GPU will not reproduce these checkpoints bit-for-bit, and nothing
  here claims it would.

## What this assessment does not cover

1. **The applicability domain is not calibrated against observed error.** Flagging
   novel molecules is half the job; showing that error actually degrades past the
   threshold, per endpoint, is what makes a flag actionable. That needs held-out
   measured data per chemical series, which I do not have.
2. **The panel in finding 4 covers 16 of 22 datasets.** The six largest were
   excluded on compute cost, not on results, and all arms are single-task where
   ADMET-AI's production models are multitask — so the finding 1 gap is bounded,
   not decomposed.
3. **v1 against v2.** The paper, the public web server and the installable package
   are not the same model. The prediction-level disagreement between them is
   unquantified here.
4. **The science.** Whether these endpoints are the right ones to model, and
   whether the chemistry is right, is not my field and is not assessed.

## Licence and attribution

Code in this repository: MIT. It depends on and analyses ADMET-AI (MIT) and the
Therapeutics Data Commons datasets, each of which carries its own licence and
citation requirements; the citations are in [`docs/CASE_STUDY.md`](docs/CASE_STUDY.md).
