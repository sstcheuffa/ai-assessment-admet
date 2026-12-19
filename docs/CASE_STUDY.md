# What a reproducibility and operations review of an ADMET model actually finds

*An independent assessment of ADMET-AI v2. December 2026.*

---

## Why this exists

A medicinal chemistry team reads a number out of a property-prediction model and
makes a decision with it — synthesise this analogue, drop that series, flag this
compound for a cardiac safety assay. The model's headline accuracy figure is what
justifies the weight placed on that number.

This report asks a narrow engineering question about one specific, good, openly
available model: **if you had to defend a prediction from it, what evidence would
you actually have?** Not whether the science is right — that is not my field — but
whether the number is reproducible, whether the accuracy figure attached to it
describes the situation it is being used in, and whether a deployment would notice
when it stopped being true.

I am not a drug scientist. I build and operate regulated infrastructure. What
follows is the kind of review an SRE gives a service before taking it on call,
applied to a model instead of a service.

**This is not a compliance assessment and contains no legal opinion.** It does not
state or imply that any artefact here meets GxP, 21 CFR Part 11, Annex 11, ICH or
EMA expectations. Where a regulatory question is adjacent, I say what evidence
exists and what a reviewer would still have to ask for.

## What was assessed

[ADMET-AI](https://github.com/swansonk14/admet_ai) v2, commit
`c65bf0418e19c65d7228f9e40da5d0152aade756` (21 February 2026) — Chemprop multitask
models trained on the Therapeutics Data Commons (TDC) ADMET datasets, published by
Swanson, Walther, Leitz, Mukherjee, Wu, Shivnaraine and Zou
([*Bioinformatics* 40(7):btae416, 2024](https://doi.org/10.1093/bioinformatics/btae416)).

It was chosen because it is one of the better open models in this space, is MIT
licensed, is actively maintained, ships with reproduction instructions, and
provides a public web server that non-specialists actually use. The point of
reviewing a good model is that its weaknesses are the ones that survive peer
review and therefore the ones a deployment will inherit.

Everything below comes from runs in [the accompanying repository](../README.md).
There are no numbers in this document that were not produced by a run I performed.
Where I could not measure something, I say so.

---

## Finding 1 — The accuracy figures the model ships are not held-out numbers

This is the finding with the most direct operational consequence, so it goes first.

ADMET-AI ships a table of per-endpoint accuracy figures inside the Python package,
at `admet_ai/resources/data/admet.csv`. The web application reads that table and
displays the figure next to the corresponding prediction. If you use ADMET-AI, this
table is the accuracy claim you are relying on.

Reading the authors' own reproduction pipeline, those figures are produced by:

1. `scripts/train_tdc_admet_all.py`, which runs `chemprop train` on the merged
   all-TDC multitask corpus, and
2. `scripts/evaluate_tdc_admet_all_multitask.py`, which scores the
   `test_predictions.csv` those runs emit.

Neither script passes a split argument. Chemprop 2.2.2's CLI defaults are
`--split RANDOM` and `--split-sizes 0.8 0.1 0.1`
(`chemprop/cli/train.py`, lines 531–546 of the installed package). So the shipped
figures are a **uniform random** 10% hold-out of the merged corpus — not the
scaffold split the TDC ADMET leaderboard uses, and not the protocol the paper's
benchmark results use. The `docs/reproduce.md` step that generates them is
captioned "Evaluate Chemprop ADMET predictors trained on the TDC ADMET Benchmark
Group data", which is not what the preceding step trains.

That matters because random and scaffold splits measure different things. A random
split lets near-identical analogues of a test molecule sit in training; a scaffold
split is designed to prevent exactly that. For a model used to score *new* chemical
series, the scaffold number is the relevant one.

### What you measure if you do the obvious QA check

The first thing a QA engineer does is take the distributed artefact and run it over
a known held-out test set. I did that: the ten checkpoints that ship inside the
package, run over TDC's official held-out test molecules for all 22 benchmark
datasets.

Those molecules are inside the corpus the distributed checkpoints were trained on,
so this is **not** a held-out evaluation, and the numbers below must not be read as
one. The point is to quantify how far wrong that check goes.

| Dataset | Metric | Shipped table | Re-scored on official test molecules |
|---|---|---|---|
| BBB_Martins | AUROC | 0.900 | **0.950** |
| hERG | AUROC | 0.839 | **0.912** |
| DILI | AUROC | 0.882 | **0.956** |
| AMES | AUROC | 0.882 | **0.930** |
| Bioavailability_Ma | AUROC | 0.716 | **0.841** |
| CYP2C9_Substrate | AUPRC | 0.370 | **0.568** |
| Caco2_Wang | R² | 0.707 | **0.848** |
| Lipophilicity_AZ | R² | 0.771 | **0.892** |
| Solubility_AqSolDB | R² | 0.817 | **0.896** |
| LD50_Zhu | R² | 0.596 | **0.809** |
| Clearance_Microsome_AZ | R² | 0.277 | **0.707** |
| Half_Life_Obach | R² | −2.39 | **−0.09** |
| VDss_Lombardo | R² | −1.21 | **−0.30** |

Full table for all 22 datasets: `results/shipped_model_eval.json`.

**Every single one of the 22 datasets moves in the optimistic direction.** Not a
single one gets worse. A uniform direction across 22 independent datasets is what
memorisation looks like; it is not what sampling noise looks like.

For scale, TDC's own architecture-matched baseline, *Chemprop-RDKit*, scores
**0.869 ± 0.027** AUROC on BBB_Martins under the official scaffold protocol
([TDC leaderboard](https://tdcommons.ai/benchmark/admet_group/07bbb/)). So for this
one endpoint there are three different numbers in circulation — roughly 0.87 under
the honest protocol, 0.900 in the shipped table, and 0.950 if you re-score the
distributed model on the benchmark — and nothing in the package distinguishes them.
(ADMET-AI itself does not appear on that leaderboard under its own name; the paper
reports benchmark-group results in a supplementary table I was not able to
retrieve, so Chemprop-RDKit is used here as the architecture-matched reference
point, not as a stand-in for ADMET-AI's own submission.)

### A second, quieter mismatch

TDC's leaderboard scores VDss, Half-Life and both Clearance endpoints with
**Spearman correlation**, and the CYP inhibition and substrate endpoints with
**AUPRC** ([protocol](https://tdcommons.ai/benchmark/admet_group/overview/)). The
shipped table reports R²/MAE and AUROC for those same endpoints. So even setting
the split aside, several shipped figures are not comparable to the leaderboard
figures a reader would mentally place beside them. R² in particular is brutal on
these endpoints — it goes negative — while Spearman stays usable, because rank
order survives where calibration does not.

### What I am not saying

I am not saying the model is bad, that the authors did anything improper, or that
the predictions are wrong. The paper itself is explicit that the production models
are multitask models trained on all the data and are a different thing from the
benchmark models. The failure is one of **artefact packaging**: the accuracy claim
that travels with the artefact, into a UI a non-specialist reads, describes a
different model under a different protocol than the one being used, and nothing in
the artefact says so.

That is a class of defect I see constantly in production systems: the metric is
correct somewhere and is displayed somewhere else.

---

## Finding 2 — The splits are sound. The datasets under them are not.

I audited all 22 benchmark datasets for leakage across the train/test boundary.
I expected to find some. I did not.

**Exact duplicates across the split boundary: zero, in all 22 datasets.** TDC's
scaffold split does the job it claims to do. Near-duplicate pressure is low too:
the median test molecule's nearest training neighbour sits at ECFP4 Tanimoto
0.29–0.60 depending on the dataset, and only 0–3.3% of test molecules have a
neighbour at ≥ 0.90. That is a well-constructed split, and it deserves saying
plainly.

Three narrower leakage channels do exist, and a string comparison misses all three:

| Dataset | Test molecules sharing a heavy-atom skeleton with a training molecule | Sharing a desalted, uncharged parent |
|---|---|---|
| hERG | 6 / 132 (4.5%) | 6 / 132 |
| Solubility_AqSolDB | 0 / 1997 | 11 / 1997 |
| CYP2C9_Veith | 1 / 2419 | 6 / 2419 |
| CYP2D6_Veith | 1 / 2626 | 4 / 2626 |
| AMES | 3 / 1457 | 0 / 1457 |
| BBB_Martins | 1 / 406 | 1 / 406 |

Small in absolute terms, and on hERG — 648 molecules, the dataset most likely to be
used for a safety call — 4.5% of the test set is a stereoisomer or protonation
variant of something in training. One of those hERG pairs carries *opposite*
labels across the split, which means part of that test set is not answerable by any
structure-based model.

### The real problem is inside the splits

| Dataset | Duplicate rows in the training pool | Duplicate rows in test | Groups of identical molecules with disagreeing labels | Widest disagreement |
|---|---|---|---|---|
| PPBR_AZ | 777 / 2231 (35%) | 216 / 559 (39%) | 691 | 62.8 percentage points |
| Clearance_Hepatocyte_AZ | 153 / 970 (16%) | 40 / 243 (16%) | 193 | 145.4 µL/min/10⁶ cells |
| LD50_Zhu | 31 / 5907 | 12 / 1478 | 30 | — |
| BBB_Martins | 43 / 1624 | 12 / 406 | 10 | label flip |
| VDss_Lombardo | 14 / 904 | 5 / 226 | 17 | — |

In PPBR_AZ, *every* duplicate group disagrees with itself. The same molecule is
recorded with plasma protein binding values up to 62.8 percentage points apart.
In Clearance_Hepatocyte_AZ the same molecule appears at both ends of a 3–150 range.

A model takes a structure and returns one number. It cannot distinguish those rows.
So the disagreement is a hard floor under the achievable error, independent of
architecture, data volume or training budget. I computed that floor on the official
test splits by treating each group of identical molecules as repeated measurements
and scoring the best possible structure-based predictor:

| Dataset | Fraction of test rows that are repeats | Best achievable MAE | Best achievable R² |
|---|---|---|---|
| PPBR_AZ | 63.7% | 1.96 | 0.913 |
| Clearance_Hepatocyte_AZ | 32.9% | 6.16 | 0.884 |
| VDss_Lombardo | 4.4% | 0.006 | ~1.00 |
| Caco2_Wang | 1.1% | 0.002 | 0.999 |
| LD50_Zhu | 1.6% | 0.003 | 0.999 |
| Lipophilicity_AZ, Solubility_AqSolDB, Clearance_Microsome_AZ, Half_Life_Obach | ≤ 1.5% | ~0 | ~1.00 |

Two consequences, and they pull in opposite directions, which is why both need
stating:

* On PPBR_AZ and Clearance_Hepatocyte_AZ, R² can never exceed ~0.91 and ~0.88. A
  reported 0.59 against a ceiling of 0.91 is a different claim from 0.59 against
  1.00 — it is closer to the ceiling than it looks.
* But the MAE floors (1.96 and 6.16) are far below the reported MAEs (6.85 and
  32.7). So on these two datasets label noise is **not** the binding constraint.
  The model has room to improve that the data does not forbid.

Reporting only the first half of that would have been the convenient story. It is
not the whole one.

This is a dataset-provenance finding, not an ADMET-AI finding. ADMET-AI consumed
TDC as given, which is the normal and correct thing to do. But anyone building a
decision process on these endpoints needs to know that a third of PPBR_AZ's test
set is repeat measurements of the same compounds disagreeing with each other.

---

## Finding 3 — Reproducibility: the inference path is solid, the training path is not pinned

### What reproduces

The inference path reproduces exactly. Predictions on a fixed ten-molecule probe
produce a byte-identical SHA-256 in a host virtualenv and in the container built
from this repository's `Dockerfile`
(`1c4b5333…`, see `results/determinism_host.json` and
`results/determinism_container.json`). Within a process, three repeated runs over
each of the 22 test sets gave a maximum absolute difference of exactly 0.0 — there
is no nondeterminism in the forward pass on CPU.

That is a real and non-trivial property. A great many deployed models cannot say it.

The container also builds and the 36-test suite passes inside it, so the
environment is not just specified but exercised.

### What does not

* **Base images are pinned by tag, not digest.** `python:3.13-slim` resolves to
  whatever that tag points at today. I deliberately did not invent a digest to
  write in — a digest the builder did not resolve themselves is a guess, and a
  wrong one fails the build in a way that looks like a network fault. The
  `Dockerfile` says where to put the real one.
* **The datasets have no content-addressed release.** TDC serves its ADMET
  archives from a Dataverse endpoint with no immutable version identifier exposed
  through the API. I worked around this by recording a SHA-256 for every
  materialised split file and raw archive in `data/tdc_group/manifest.json`, which
  lets a later run prove it got the same bytes — but cannot make the upstream
  reissue them.
* **ADMET-AI v1 and v2 are different models.** The paper and the public web server
  are v1 (Chemprop with RDKit descriptors). The installable package is v2 (Chemprop
  2, no RDKit features), retrained from scratch, and the README is explicit that
  predictions will not match. A citation to the paper is therefore not a citation
  to the artefact you installed. The 1.4.0 tag is still available, which is more
  than most projects manage.
* **Two mutually incompatible environments.** PyTDC 1.1.15 pins
  `cellxgene-census==1.15.0`, which has no wheel for current Python versions and
  has nothing to do with ADMET. Installing PyTDC alongside chemprop is impossible;
  ADMET-AI's own documentation tells you to keep a separate Python 3.10
  environment purely to download data. I resolved it by installing PyTDC with
  `--no-deps` and pinning the packages its loaders actually import, which also let
  both stages run on the same Python 3.13. It works, but "install this with
  dependency resolution disabled" is a step that will not survive a validated
  software process unaltered.
* **Training is not bit-reproducible across hardware.** Everything here ran on four
  CPU cores with no GPU. I make no claim that GPU training reproduces these
  checkpoints.

### Did the published numbers reproduce?

Partly, and the honest answer has three parts.

* The **shipped accuracy table** could not be reproduced as a held-out evaluation,
  because it is not one (Finding 1). I reproduced its *provenance* from source
  instead, which is the more useful result.
* The **inference artefact** reproduces exactly across environments.
* The **benchmark-group numbers** I regenerated myself under the official protocol
  — see Finding 4. These are my own runs with chemprop 2.2.2, not a replication of
  the paper's v1 chemprop-RDKit runs, and the paper's own per-dataset table was in
  a supplementary file I could not retrieve, so I cannot claim to have reproduced
  or failed to reproduce it.

---

## Finding 4 — How much of a headline number is the split

<!-- PANEL_SECTION -->

---

## Finding 5 — A deployed model cannot tell you it is out of its depth

Everything above is about the accuracy claim. This section is about the thing that
has no claim attached at all.

ADMET-AI returns a number for every molecule it can featurise. There is no signal
in the output distinguishing a molecule from the middle of its training
distribution from one it has never seen anything like. For a platform whose stated
purpose is screening *large-scale chemical libraries*, that is the gap that matters
operationally: the published accuracy is an average over molecules drawn from the
training distribution, and a library is not that.

So I built the missing layer and ran it. All of it is in
`src/admet_assess/`, with 36 tests.

**Input validation** (`validation.py`) — rules split explicitly into *error*
(prediction withheld) and *warning* (prediction issued, flag attached). Size,
weight and charge bounds are derived from the model's own training corpus at the
central 99%, not asserted.

**Applicability domain** (`applicability.py`) — two views, because they catch
different things. Mean ECFP4 Tanimoto to the five nearest training molecules
answers "has the model seen anything like this"; a PCA-whitened Mahalanobis
distance over twelve interpretable descriptors catches molecules that share
substructures with the corpus but sit outside it in size or lipophilicity.
Thresholds are **calibrated, not chosen**: a held-out sample of the training corpus
is scored against the rest, and the flag fires below that sample's 5th percentile.
A flag therefore means "more novel than 95% of the model's own training data",
which is a statement a reviewer can check. Calibrated against all 52,665 unique
molecules in the 41 TDC ADMET datasets ADMET-AI trains on.

**Drift detection** (`drift.py`) — PSI on fixed reference quantile bins plus a
two-sample KS test, per descriptor and per prediction column, against a stored
reference. Both are reported because they disagree informatively: KS p-values go
significant on trivial shifts once a batch is large, while PSI ignores sample size
entirely.

### What it catches

Three batches through the guarded service:

| Batch | n | Released | Refused | Released but flagged out-of-domain | Input drift |
|---|---|---|---|---|---|
| Approved drugs (DrugBank, sampled) | 1000 | 874 | 126 | 131 | moderate (max PSI 0.17) |
| Linear peptides, 3–12 residues | 120 | 120 | 0 | **112 (93%)** | significant (max PSI 12.6) |
| Malformed intake inputs | 15 | 3 | 12 | 0 | significant |

The peptide row is the one to look at. **Not one peptide was refused** — they are
perfectly valid organic molecules and every parser accepts them. Validation alone
would have let all 120 through with confident-looking numbers: mean predicted
Caco-2 permeability of −8.70 log units, mean BBB penetration 0.06. Those numbers
are not obviously wrong, which is precisely the danger — the direction is
chemically plausible, so nobody would query them. Only the applicability domain
distinguishes them, flagging 112 of 120.

And it is worth being precise about *which* criterion flagged them, because the
result argues against the obvious single-metric design
(`results/domain_breakdown.json`):

| Batch | Flagged by similarity only | By descriptor distance only | By both | In domain |
|---|---|---|---|---|
| DrugBank | 52 | 72 | 7 | 743 |
| Peptides | **0** | **112** | 0 | 8 |

**Not one peptide was flagged on structural similarity.** Their median
nearest-neighbour Tanimoto is 0.479, comfortably above the corpus's own 5th
percentile of 0.330 — because a peptide is built from amide bonds and ordinary
amino-acid side chains, every one of which the training corpus contains in
abundance. On ECFP4 they look familiar. It is only in descriptor space that they
are obviously foreign: median Mahalanobis distance 8.92 against a threshold of
4.06. A similarity-only applicability domain — which is the common implementation
— would have passed all 120 as in-domain.

The converse also holds: on DrugBank, 52 molecules were caught by similarity that
descriptor distance missed. Each view catches molecules the other does not, which
is the empirical justification for carrying both. Every descriptor in the panel
also drifts significantly on the peptide batch (max PSI 12.6), so a batch-level
monitor catches the series change even without per-molecule scoring.

The DrugBank control behaves as a control should: drift moderate, no descriptor
individually significant. The 126 refusals are mostly salt forms and
metal-containing drugs (104 multi-fragment, 107 off-whitelist elements, overlapping)
— correct behaviour, and a real deployment would desalt upstream rather than refuse.
That 13% refusal rate on *approved drugs* is itself the finding: an intake pipeline
that does not standardise will lose one in eight real compounds, silently, because
ADMET-AI drops molecules it cannot featurise without raising. I saw that directly:
two molecules in Solubility_AqSolDB's test set came back with no prediction at all,
which surfaces as `NaN` and would quietly become a zero in anything that did not
check.

On the malformed batch, 12 of 15 were refused with a named rule — valence errors,
dummy atoms, cisplatin, a ferricyanide complex, a bare sodium ion. The three that
passed (a deprotonated acid, a dipeptide, and a 20-atom chain) passed correctly:
they are chemically real, and two of them carry size warnings.

### What the applicability domain does not do

It does not tell you the prediction is wrong. It tells you the published accuracy
figure does not cover this molecule. Those are different statements, and conflating
them is the standard way applicability-domain work gets oversold. I did not
calibrate flag rate against observed error, because doing that properly needs
held-out measured data per endpoint and per chemical series, which I do not have.
That is the obvious next piece of work and I am not claiming it here.

---

## Finding 6 — Provenance: what an audit trail can and cannot establish

`provenance.py` emits one hash-chained JSON record per prediction. Each record
carries: the input as received and its canonical form with content hashes of both;
every validation finding; the applicability-domain score; the SHA-256 of every
model checkpoint that contributed; resolved versions of the nine packages that can
change a numeric prediction; the git commit **and whether the working tree was
clean**; the container image digest; the dataset manifest digest; the predictions;
and the hash of the previous record.

It records withheld predictions too, with the reason. A trail that logs only
released predictions cannot answer "was anything suppressed", which is the question
an auditor actually asks.

`verify_trail()` re-verifies both the per-record hashes and the chain, and
distinguishes an **edited** record from a **removed** one. Both cases are tested
(`test_trail_detects_an_edited_record`, `test_trail_detects_a_removed_record`). In
the monitoring run, all three trails verified intact.

### Would it withstand a regulatory question?

Asked honestly, in the only form I can answer it — as an engineer describing
evidence, not as anyone's compliance advisor.

**It answers "where did this number come from".** Given a record you can identify
the exact weights, code revision, library versions and input, and re-run them. That
is more than most deployed models can produce, and it is the foundation everything
else sits on.

**It does not answer several things a reviewer would ask next:**

* **Who, authenticated.** The record captures the OS user. That is evidence of a
  process, not of a person. There is no authenticated identity and no signature,
  so the trail cannot attribute an action to an individual.
* **Tamper-evident, not tamper-proof.** The hash chain detects editing and removal
  of records in the middle. It does not stop anyone who can write the file from
  rewriting the whole chain from a chosen point. Making that hard requires an
  append-only store or external anchoring of chain heads — neither is here, and
  claiming otherwise would be the easiest lie in this document.
* **No clock you can trust.** Timestamps come from the host clock, unattested.
* **The container digest is self-reported.** It is whatever was passed in at build
  time. A container can only report what it was told.
* **Nothing is validated.** The code has tests; it has no qualification evidence,
  no change-control record, no documented intended use. "Tested" and "validated"
  are different words in this industry and I am using the first one.
* **The upstream data cannot be pinned by content.** See Finding 3.

The most useful way to put it: this trail would let an engineer answer a
regulator's question *factually*. It would not, on its own, satisfy a reviewer that
the process producing the answer was under control. Those are genuinely different
bars, and the gap between them is organisational — change control, qualification,
intended-use documentation, authenticated identity — not technical. The technical
part is the easy part, and it is the part I have done here.

---

## What I would do next

Honest about scope. Four things this assessment does not cover:

1. **Calibrate the applicability domain against observed error.** Flagging novel
   molecules is only half the job; showing the error actually degrades past the
   threshold, per endpoint, is what makes the flag actionable.
2. **Complete the panel.** The retraining in Finding 4 covers 16 of 22 benchmark
   datasets; the five largest were excluded on compute grounds, not on results.
3. **Reconcile v1 against v2.** The paper, the public web server and the installable
   package are not the same model. Quantifying the prediction-level disagreement
   between them would tell a user how much a citation to the paper is worth.
4. **Append-only storage for the audit trail.** The chain is tamper-evident; making
   it tamper-resistant is a storage problem, not a cryptography problem.

## Reading this as a vendor pitch

It partly is one, and saying so is better than pretending otherwise. What I think
it demonstrates is narrow and specific: given an in-silico model that a decision
depends on, I can establish what its stated accuracy actually measures, find the
gap between that and the way it is being used, build the monitoring the model does
not ship with, and produce an audit trail — and then tell you precisely where that
trail stops being sufficient, rather than overselling it.

The findings here are not exotic. Every one of them is the same defect class I
spent years finding in production infrastructure: a metric measured in one place
and displayed in another, data whose provenance nobody re-derived, and a system
with no signal for "I am outside the conditions I was tested under". The chemistry
is new to me. The failure modes are not.

---

## Reproducing this

See [the repository README](../README.md). Every figure in this document maps to a
file under `results/`:

| Section | Produced by | Raw output |
|---|---|---|
| Finding 1 | `pipelines/06_eval_shipped_model.py` | `results/shipped_model_eval.json` |
| Finding 2 (leakage) | `pipelines/02_leakage_audit.py` | `results/leakage/` |
| Finding 2 (noise ceiling) | `pipelines/03_label_noise.py` | `results/label_noise.json` |
| Finding 3 | `pipelines/09_determinism_check.py`, `Dockerfile` | `results/determinism_{host,container}.json` |
| Finding 4 | `pipelines/04_train_panel.py`, `07_aggregate_panel.py` | `results/panel_results.json` |
| Finding 5 | `pipelines/05_fit_monitoring.py`, `08_monitoring_demo.py`, `10_domain_breakdown.py` | `results/monitoring_calibration.json`, `results/monitoring_demo.json`, `results/domain_breakdown.json` |
| Finding 6 | `src/admet_assess/provenance.py` | `results/audit/*.jsonl` |

## Sources

- Swanson K, Walther P, Leitz J, Mukherjee S, Wu JC, Shivnaraine RV, Zou J.
  ADMET-AI: a machine learning ADMET platform for evaluation of large-scale
  chemical libraries. *Bioinformatics* 40(7):btae416, 2024.
  doi:10.1093/bioinformatics/btae416
  <https://academic.oup.com/bioinformatics/article/40/7/btae416/7698030>
- ADMET-AI source repository. <https://github.com/swansonk14/admet_ai>
- Therapeutics Data Commons, ADMET Benchmark Group.
  <https://tdcommons.ai/benchmark/admet_group/overview/>
- TDC BBB_Martins leaderboard.
  <https://tdcommons.ai/benchmark/admet_group/07bbb/>
- Chemprop. <https://github.com/chemprop/chemprop>
