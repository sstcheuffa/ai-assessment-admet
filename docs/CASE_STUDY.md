# What a reproducibility and operations review of an ADMET model actually finds

*An independent assessment of ADMET-AI v2. December 2026.*

---

## Summary

Six findings, from 160 retrained models, 22 audited datasets and three monitored
prediction batches. Every number traces to a run in the accompanying repository.

1. **The accuracy figures ADMET-AI ships inside the package, and shows in its web
   UI, are not held-out numbers.** They come from chemprop's default *random*
   80/10/10 split of the all-TDC corpus, not the scaffold split the leaderboard
   uses. Re-scoring the distributed checkpoints on TDC's official test molecules
   gives a more optimistic figure in **all 22 datasets without exception** — BBB
   AUROC 0.950 against a shipped 0.900, Caco-2 R² 0.848 against 0.707 — because
   those molecules were in the training corpus.
2. **TDC's splits are clean; its datasets are not.** Zero exact duplicates cross
   the train/test boundary in any of the 22 sets. But 64% of PPBR_AZ's test rows
   are repeat measurements of the same molecule, every duplicate group disagrees
   with itself, and the widest disagreement is 62.8 percentage points. That puts a
   hard ceiling of R² ≈ 0.91 on that endpoint for any structure-based model.
3. **Inference is bit-for-bit reproducible; training provenance is not.**
   Predictions hash identically across a host virtualenv and a container. Base
   images are tag-pinned, the upstream datasets have no content-addressed release,
   and the paper describes a different model version than the one you can install.
4. **The split explains some of finding 1, but not most of it.** Under a controlled
   comparison — same data, same architecture, only the split changed — random
   splitting buys a mean of +0.026 AUROC and +0.074 Spearman, not the +0.05 to
   +0.20 seen in finding 1. Two endpoints are worse than they look:
   Bioavailability_Ma scores AUROC **0.462** under the honest protocol, below
   chance, consistently.
5. **A similarity-only applicability domain would have missed every out-of-domain
   molecule that mattered.** Of 120 peptides fed to the model, zero were refused by
   input validation and zero were flagged on fingerprint similarity — but 112 were
   caught in descriptor space. The model returned confident numbers for all of
   them.
6. **The audit trail answers "where did this number come from" and not "was the
   process under control."** It is tamper-evident, not tamper-proof; it records an
   OS account, not an authenticated person; and nothing in it is validated in the
   sense this industry means by that word.

There is also a methodological aside in finding 4 that applies to every TDC
leaderboard: the quoted ± is **5.3× smaller** than the seed-to-seed variation when
the test set is allowed to vary, because TDC holds the test set fixed across all
five seeds. It is not the uncertainty on the number.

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

For scale, TDC's architecture-matched baseline *Chemprop-RDKit* scores
**0.869 ± 0.027** AUROC on BBB_Martins under the official scaffold protocol
([TDC leaderboard](https://tdcommons.ai/benchmark/admet_group/07bbb/)). So for this
one endpoint there are three different numbers in circulation — roughly 0.87 under
the honest protocol, 0.900 in the shipped table, and 0.950 if you re-score the
distributed model on the benchmark — and nothing in the package distinguishes them.

That Chemprop-RDKit entry is not an architecture-matched *proxy* for ADMET-AI. It
is ADMET-AI's own benchmark-group result, under a different name.

> **Correction.** An earlier version of this report said that ADMET-AI did not
> appear on the TDC leaderboard under its own name, and that the paper's
> benchmark-group figures were in a supplementary table I had not been able to
> retrieve — so it used Chemprop-RDKit as an architecture-matched *proxy*. That was
> wrong. The section below is the corrected account, arrived at by going back for
> the figures. I am leaving the correction visible rather than quietly editing it
> out: an assessment that hides its own revisions is worth less than one that shows
> them.

### Where the paper's benchmark numbers actually live

The paper cites its per-dataset benchmark-group results to a supplementary table
that is not in the open-access full text. The numbers are, however, in a file the
authors released themselves. `docs/reproduce.md` at tag `v_1.4.0` of the ADMET-AI
repository tells the reader to download `TDC ADMET Results.xlsx` from a public
Google Sheet and feed it to `scripts/plot_tdc_results.py`, which is the script that
draws the paper's TDC figures. I downloaded that workbook (26 sheets, 80,443 bytes)
and read it.

Two things in it settle the question.

**First, "Chemprop-RDKit" is the name ADMET-AI is benchmarked under.** The
workbook's summary sheets carry columns `Leaderboard Mean` and
`Leaderboard Standard Deviation`, and for **all 22 datasets** those values are
identical, to the digit, to the TDC leaderboard's *Chemprop-RDKit* entry — which is
submitted by Kyle Swanson, ADMET-AI's first author. The plotting script makes it
explicit; at line 80 it renames the model before drawing:

```python
model_to_new_name = {
    "Chemprop-RDKit": "ADMET-AI",
    ...
}
```

That is the whole answer to "why is ADMET-AI not on the leaderboard". It is on the
leaderboard, under the name of the architecture it uses. The paper's own text
agrees: it describes the benchmark arm as "one Chemprop-RDKit model per each of the
five train/validation/test splits".

**Second, the ensemble figure is not on the leaderboard at all.** The workbook has a
separate `Leaderboard Ensemble` column — one figure per dataset, no ±. The plotting
script maps `Leaderboard Mean` → `Single` and `Leaderboard Ensemble` → `Ensemble`
(lines 254–256), so this is the paper's single-versus-ensemble comparison. The
ensemble is the better figure on **20 of 22** datasets, equal on 1 (HIA_Hou) and
worse on 1 (CYP2C9_Substrate). It is also the configuration ADMET-AI actually
ships. No leaderboard entry corresponds to it.

### The authors' reported figures beside mine

Every column below is a real measurement: the first two are read out of the
authors' released workbook, the third is my re-score of the distributed
checkpoints, the fourth is the mean of my own five-seed scaffold runs.

| Dataset | Metric | Authors, single model | Authors, ensemble | Shipped checkpoints re-scored | My scaffold runs (5 seeds) |
|---|---|---|---|---|---|
| Caco2_Wang | MAE | 0.330 ± 0.024 | 0.318 | 0.218 | 0.318 ± 0.005 |
| Lipophilicity_AstraZeneca | MAE | 0.467 ± 0.006 | 0.456 | 0.291 | 0.438 ± 0.006 |
| Solubility_AqSolDB | MAE | 0.761 ± 0.025 | 0.729 | 0.537 | — |
| PPBR_AZ | MAE | 8.288 ± 0.173 | 8.095 | 5.676 | 8.018 ± 0.145 |
| VDss_Lombardo | Spearman | 0.389 ± 0.075 | 0.448 | 0.478 | 0.475 ± 0.038 |
| Clearance_Hepatocyte_AZ | Spearman | 0.430 ± 0.021 | 0.435 | 0.673 | 0.343 ± 0.011 |
| Clearance_Microsome_AZ | Spearman | 0.599 ± 0.025 | 0.618 | 0.758 | 0.451 ± 0.033 |
| Half_Life_Obach | Spearman | 0.239 ± 0.019 | 0.244 | 0.449 | 0.104 ± 0.129 |
| LD50_Zhu | MAE | 0.625 ± 0.022 | 0.609 | 0.336 | — |
| Bioavailability_Ma | AUROC | 0.667 ± 0.068 | 0.692 | 0.841 | 0.462 ± 0.010 |
| HIA_Hou | AUROC | 0.981 ± 0.002 | 0.981 | 0.999 | 0.941 ± 0.013 |
| Pgp_Broccatelli | AUROC | 0.886 ± 0.016 | 0.890 | 0.965 | 0.909 ± 0.004 |
| BBB_Martins | AUROC | 0.869 ± 0.027 | 0.912 | 0.950 | 0.871 ± 0.006 |
| CYP2C9_Substrate_CarbonMangels | AUPRC | 0.400 ± 0.008 | 0.395 | 0.568 | 0.382 ± 0.005 |
| CYP2C9_Veith | AUPRC | 0.777 ± 0.003 | 0.786 | 0.871 | — |
| CYP2D6_Substrate_CarbonMangels | AUPRC | 0.686 ± 0.031 | 0.710 | 0.790 | 0.642 ± 0.007 |
| CYP2D6_Veith | AUPRC | 0.673 ± 0.007 | 0.688 | 0.805 | — |
| CYP3A4_Substrate_CarbonMangels | AUROC | 0.619 ± 0.030 | 0.637 | 0.751 | 0.567 ± 0.003 |
| CYP3A4_Veith | AUPRC | 0.876 ± 0.003 | 0.883 | 0.931 | — |
| AMES | AUROC | 0.850 ± 0.004 | 0.862 | 0.930 | — |
| DILI | AUROC | 0.887 ± 0.011 | 0.896 | 0.956 | 0.914 ± 0.005 |
| hERG | AUROC | 0.840 ± 0.007 | 0.846 | 0.911 | 0.776 ± 0.007 |

Machine-readable: `results/authors_reported_comparison.json`.

Three things to take from the table.

* **The re-score is more optimistic than the authors' ensemble figure on all 22
  datasets.** That is the same uniform direction reported above, now measured
  against the authors' best published number rather than the shipped table. It is
  the strongest single piece of evidence that the re-score reflects memorisation.
* **My scaffold runs are not a replication, and the gap shows why.** They land
  within a few points on the structural endpoints — Caco2 0.318 vs 0.330,
  PPBR 8.018 vs 8.288, BBB 0.871 vs 0.869, Pgp 0.909 vs 0.886, DILI 0.914 vs
  0.887 — but fall well short on the rank-correlation endpoints
  (Clearance_Microsome 0.451 vs 0.599, Half_Life 0.104 vs 0.239) and on
  Bioavailability_Ma (0.462 vs 0.667). Across the 16 datasets I ran, mine are
  better on 7 and worse on 9. The known difference is the feature set: the authors'
  entry is Chemprop-**RDKit**, chemprop v1 with 200 RDKit 2D descriptors appended,
  while my panel is plain Chemprop 2.2.2 with no descriptor features. My runs
  answer a different question — how much of a headline number is the split
  (Finding 4) — and they are internally controlled for that. They are not a
  reproduction attempt of the paper's figures, and I do not present them as one.
* **The ± in the published figures is still the across-split ±**, not a
  cross-validation interval. That is Finding 2, and the workbook does not change
  it.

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
| CYP3A4_Veith | 1 / 2467 | 2 / 2467 |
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
environment is not just specified but exercised. Running the whole monitoring demo
inside the container reproduced the host run exactly — same release counts, same
flag counts, same drift verdicts — and the resulting audit records carry the image
digest, the git commit and all nine package versions (see Finding 6).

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
  — see Finding 4. I did retrieve the authors' own per-dataset figures, from the
  results workbook their reproduction guide points to, and the comparison is in
  Finding 1. My runs are plain Chemprop 2.2.2 single-task models where theirs are
  Chemprop-RDKit, so the two are not the same experiment and I do not claim to have
  reproduced or failed to reproduce their table. What I can now state exactly is
  the size of the gap, dataset by dataset.

---

## Finding 4 — How much of a headline number is the split

To separate "the split was generous" from "the model is good", the two have to be
varied one at a time. I retrained **160 Chemprop models**: 16 of the 22 benchmark
datasets, two split regimes, five seeds each. Identical architecture, identical
epochs, identical chemprop version; the *only* difference between arms is how the
test set was drawn.

* **scaffold** — TDC's official held-out scaffold test split, with TDC's own 5-fold
  train/validation resplit of the remaining pool. This is the leaderboard protocol.
* **random** — the same molecules, the same train/validation/test *sizes*, test set
  drawn uniformly at random. This is the regime ADMET-AI's shipped table uses.

The six largest datasets (the three CYP inhibition panels at 12k–13k molecules,
Solubility_AqSolDB at 10k, AMES and LD50_Zhu at ~7k) were excluded for compute cost
on four CPU cores — not for their results. These are single-task models, where
ADMET-AI's production models are multitask, so the arms are comparable to each
other but not directly to ADMET-AI's own figures.

### Classification (mean of 5 seeds)

| Dataset | Scaffold AUROC | Random AUROC | Gap |
|---|---|---|---|
| Bioavailability_Ma | 0.462 ± 0.010 | 0.643 ± 0.064 | **+0.181** |
| CYP3A4_Substrate | 0.567 ± 0.003 | 0.639 ± 0.035 | +0.072 |
| hERG | 0.776 ± 0.007 | 0.816 ± 0.034 | +0.041 |
| BBB_Martins | 0.871 ± 0.006 | 0.911 ± 0.014 | +0.040 |
| Pgp_Broccatelli | 0.909 ± 0.004 | 0.924 ± 0.022 | +0.015 |
| CYP2D6_Substrate | 0.776 ± 0.005 | 0.762 ± 0.024 | −0.014 |
| DILI | 0.914 ± 0.005 | 0.883 ± 0.034 | −0.032 |
| HIA_Hou | 0.941 ± 0.013 | 0.909 ± 0.035 | −0.032 |
| CYP2C9_Substrate | 0.628 ± 0.004 | 0.593 ± 0.043 | −0.035 |

### Regression (mean of 5 seeds)

| Dataset | Scaffold Spearman | Random Spearman | Gap | Scaffold R² | Random R² |
|---|---|---|---|---|---|
| Half_Life_Obach | 0.104 | 0.281 | **+0.177** | −0.238 | −0.203 |
| Clearance_Hepatocyte_AZ | 0.343 | 0.473 | +0.129 | 0.059 | 0.177 |
| PPBR_AZ | 0.647 | 0.731 | +0.084 | 0.357 | 0.572 |
| Clearance_Microsome_AZ | 0.451 | 0.509 | +0.058 | 0.128 | 0.198 |
| VDss_Lombardo | 0.475 | 0.529 | +0.054 | −0.094 | −0.067 |
| Caco2_Wang | 0.798 | 0.813 | +0.015 | 0.700 | 0.695 |
| Lipophilicity_AZ | 0.860 | 0.863 | +0.003 | 0.758 | 0.722 |

### What this says

**The split effect is real, modest on average, and highly heterogeneous.** Mean
AUROC gap +0.026 (median +0.015), positive in 5 of 9 datasets. Spearman is the
consistent one: positive in **7 of 7** regression datasets, mean +0.074. R² mean
+0.060.

So a random split does make a model look better — but typically by one to four
AUROC points, not by the five to twenty points seen in Finding 1. **Split choice
alone does not explain the Finding 1 gap.** The remainder has to come from
somewhere else, and the obvious candidate is that the distributed checkpoints were
trained on the molecules being scored. I cannot prove that decomposition
rigorously, because my panel is single-task and ADMET-AI's production models are
multitask, so I will not claim it as proven — but the magnitudes do not permit the
split to be the whole story.

Taking BBB_Martins as the one endpoint where all four numbers exist: 0.871 (my
scaffold arm, matching TDC's own Chemprop-RDKit baseline at 0.869 almost exactly,
which is a useful validation that my pipeline is sane) → 0.911 (my random arm) →
0.900 (ADMET-AI's shipped table, random split, multitask) → 0.950 (distributed
model re-scored on molecules it saw in training). Each step up is a change in
protocol, not in capability.

**Two endpoints are worse than they look.** Bioavailability_Ma scores AUROC 0.462
under the honest protocol — *below chance*, consistently, across five seeds with a
standard deviation of 0.010. CYP3A4_Substrate manages 0.567. A single-task graph
model on these endpoints is not learning anything transferable to a new scaffold.
Anyone using an oral-bioavailability prediction to triage a novel series should know
that. (ADMET-AI's multitask model does better here — 0.716 in its own table — which
is a genuine argument for multitask learning on small, hard endpoints, and worth
saying since most of this section is critical.)

### The finding I did not expect: the error bars mean something different in each arm

Averaged across the panel, the standard deviation across five seeds is **5.3× larger
in the random arm than in the scaffold arm** for AUROC (0.034 vs 0.006), 2.4× for R²,
1.4× for Spearman.

That is not because random splits are noisier models. It is because in TDC's
protocol **the test set is identical across all five seeds** — only the
train/validation partition is resampled. In the random arm the test set is redrawn
every seed. So the ± on a TDC leaderboard entry measures sensitivity to the
train/validation partition, and says nothing at all about sensitivity to which
molecules landed in the test set.

That matters when reading any of these leaderboards. A quoted 0.871 ± 0.006 invites
the reading "±0.006 is the uncertainty on this number". It is not. On a 406-molecule
test set the binomial uncertainty alone is far larger, and my random arm — where the
test set does vary — shows 0.014 on the same endpoint. The honest reading of a TDC
error bar is "this is how much the number moves if you reshuffle training, holding
the test set fixed", which is a narrower claim than readers give it credit for.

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
which is a statement a reviewer can check. Calibrated against the 52,655 usable molecules of the 52,665 unique SMILES in the
41 TDC ADMET datasets ADMET-AI trains on (10 do not parse under RDKit
2025.09.5 — itself a small provenance signal).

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

The run header from the containerised monitoring run, abridged
(`results/audit/peptides.jsonl`):

```json
{
  "code": {
    "branch": "master",
    "commit": "e0e80956d7a2f9e0fb6e29f42af69e376c7c6d70",
    "uncommitted_file_count": 3,
    "working_tree_clean": false
  },
  "container": {
    "hostname": "97efd2f3d251",
    "image_digest_env": "sha256:d7750f785dd1fab72cdd31d83a18eea6561bef579f259793bac78ae41b7dd8af",
    "image_tag_env": "admet-assess:model",
    "in_container": true
  },
  "dataset_manifest": {
    "path": "data/tdc_group/manifest.json",
    "sha256": "d503fa66432c7de9f42fd0f92001db5515d65d3496c5a9c63508f7edea7d37f2"
  },
  "software": {
    "packages": {
      "admet_ai": "2.0.1", "chemprop": "2.2.2", "lightning": "2.6.1",
      "numpy": "2.4.2", "pandas": "2.3.3", "rdkit": "2025.9.5",
      "scikit-learn": "1.8.0", "scipy": "1.17.0", "torch": "2.10.0+cpu"
    },
    "python": "3.13.18"
  }
}
```

Note `working_tree_clean: false`. The run was launched while three result files
were being rewritten, and the header says so rather than quietly recording a
commit that does not describe the code that ran. A trail that cannot admit this is
worse than no trail, because it looks authoritative.

And one prediction record from the same run:

```json
{
  "sequence": 2,
  "input": {
    "canonical_smiles": "CC(C)C[C@H](NC(=O)CNC(=O)[C@H](CCCCN)NC(=O)[C@@H](N)CC(N)=O)C(=O)N[C@@H](CC(N)=O)C(=O)O",
    "canonical_sha256": "2ba9b376fb5c3219edb8eca03c7ee17e083850729af7b514663dcf532a863624"
  },
  "applicability_domain": {
    "in_domain": false,
    "knn_similarity": 0.4592,
    "mahalanobis": 5.861,
    "similarity_percentile_vs_training": 25.0,
    "reasons": ["descriptor-space distance 5.86 exceeds the 95th-percentile training threshold of 4.06"]
  },
  "predictions": {"BBB_Martins": 0.1402, "Caco2_Wang": -7.6449, "DILI": 0.0187, "hERG": 0.0325},
  "released": true,
  "release_reason": "released with out-of-domain flag: descriptor-space distance 5.86 exceeds the 95th-percentile training threshold of 4.06",
  "previous_record_hash": "bb317a0b3945dbab17de0add45c5f53a5045320a6cc11d6c3f0b21dcaf494930",
  "record_hash": "4d7c9acbb3d81f52b945c553b9401f879648f8fc2440209e7ca9314c12c41ced"
}
```

Those four numbers are exactly the kind that would otherwise be pasted into a
spreadsheet with nothing attached. Here they arrive with the reason they should
not be trusted on their own.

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
   datasets; the six largest were excluded on compute grounds, not on results.
   Running them, and running a multitask arm, would let the Finding 1 gap be
   decomposed into split effect and memorisation properly rather than bounded.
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
- ADMET-AI authors' released results workbook, `TDC ADMET Results.xlsx`, linked from
  `docs/reproduce.md` at tag `v_1.4.0` of the ADMET-AI repository.
  <https://docs.google.com/spreadsheets/d/1bh9FEHqhbfHKF-Nxjad0Cpy2p5ztH__p0pijB43yc94/edit>
- Chemprop. <https://github.com/chemprop/chemprop>
