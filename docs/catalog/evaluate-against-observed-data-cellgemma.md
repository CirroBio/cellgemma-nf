### Evaluate Against Observed Data (CellGemma)

[![Data Type](https://img.shields.io/badge/Data%20Type-CellGemma%20Evaluation-blue)]()

Measures how well CellGemma predicts perturbations you have already run. It
takes a screen that contains both a control arm and perturbed arms, builds the
observed log fold change for each arm, predicts the same perturbations from
the control arm alone, and reports how closely the two agree.

Run this before you trust CellGemma on a new system, and again whenever you
change decoder. It is the only mode that produces an accuracy number for your
own data; every other mode produces predictions with no ground truth attached.
A sensible pattern is to hold back a handful of perturbations you have already
characterized, evaluate on those, and use the result to decide whether a
larger prediction run is worth the GPU time.

The headline number is the residual correlation against the mean-shift
baseline, not the raw correlation. Every prediction from a decoder carries
that decoder's dataset-wide mean shift, and that shift on its own already
correlates with observed log fold changes — in the technical report's splits
it reaches Pearson 0.26 to 0.53 without the model contributing anything. A raw
correlation therefore looks impressive while saying nothing about whether the
model learned anything about your perturbation.

!!! note
    Research use only. CellGemma outputs are computational hypotheses
    requiring laboratory validation; not for clinical diagnosis,
    patient care or medical decisions.

    This pipeline runs CellGemma, a model developed and released by
    Google DeepMind under the Apache License 2.0. "CellGemma" and
    "Gemma" are marks of Google LLC, used here only to identify the
    model this pipeline runs. This pipeline is not a Google product.
    Cirro is not affiliated with, endorsed by, or sponsored by Google.

!!! warning
    Human data only. Mouse data is refused, and the pipeline checks for it
    before anything else, because uppercased mouse gene symbols are
    indistinguishable from human ones. The input must also hold raw integer
    counts — an already-normalized matrix is rejected rather than silently
    rescaled.

**Inputs**

A single-cell dataset holding raw counts for both the control arm and the
perturbed arms of one screen, in a single file. Any of:

- Single Cell RNA-Seq (nf-core/scrnaseq) — pick a `_filtered_matrix.h5ad` or
  `_cellbender_filter_matrix.h5ad` file. A `_raw_matrix.h5ad` file is refused:
  it contains empty droplets as well as cells.
- Cell Ranger (gene expression, multi, or flex) — pick a
  `filtered_feature_bc_matrix.h5` file.
- Uploaded single-cell data — an `.h5ad` file with raw counts.

**Parameters**

- *Observed Perturbation Screen* — the file to read, picked from the dataset
  above.
- *Perturbation Column* — the cell metadata column naming the perturbation
  applied to each cell, for example `guide_identity` or `treatment`.
- *Control Value* — the value in that column marking unperturbed cells, for
  example `non-targeting` or `DMSO`. Those cells become the control profile
  every prediction starts from.
- *Observed Label Mapping* — one row per perturbed arm you want scored. Each
  row gives the value as it appears in the perturbation column, an id, the
  perturbation type, and the fields that type needs: Genes for knockdown,
  activation and cytokine; Name, SMILES, Concentration and Unit for drug.
  Arms with no row are ignored, so this is also how you choose a subset.
- *Expression Decoder* — the dataset context predictions are decoded into.
  Pick the one matching your assay and perturbation type.
- *Custom Decoder Folder* — a decoder you trained with **Train Expression
  Decoder (CellGemma)**, or obtained yourself. Overrides *Expression Decoder*.
- *Library Depth (S)* and *Pseudobulk Cells (k)* — required with a custom
  decoder, ignored otherwise.
- *Minimum Cells per Arm* — an arm with fewer cells is skipped rather than
  scored on too few cells. Skipped arms are named in the run's warnings and
  counted in `summary.json` as `n_arms_below_min_cells`. The default is 50,
  matching the minimum **Build Control Profiles (CellGemma)** applies.
- *Replicates* — generations per prediction. Output is sampled at temperature
  0.7, so replicates measure the model's sampling variation, not biological
  variation.
- *Maximum Generated Tokens* — the length cap on each ranked gene list, at
  about 2 tokens per gene.
- *Predictions per GPU Task*, *Random Seed*, *Look Up Missing SMILES in
  PubChem* — as in **Predict Perturbation Responses (CellGemma)**.
- *Gene Symbol Column*, *Counts Layer* — as in **Build Control Profiles
  (CellGemma)**.

**Outputs**

| File | Contents |
|------|----------|
| `index.html` | The CellGemma Explorer for the prediction half of this run. Open it with Visualize → Web Viewer |
| `evaluation/summary.json` | The headline numbers, including the median residual correlation and the mean-shift baseline it is measured against |
| `evaluation/per_perturbation_metrics.csv` | One row per perturbation: residual correlation, centered log-fold-change correlation, baseline correlation, top-50 overlap up and down, sign agreement, cell counts |
| `evaluation/gene_scatter.parquet` | Predicted against observed values per gene, the data behind the scatter figure |
| `evaluation/observed_pseudobulk.h5ad` | The observed pseudobulk matrix the comparison was made against, so a reviewer can redo it |
| `figures/evaluation_vs_baseline.png` | Each perturbation's residual correlation against its mean-shift baseline |
| `figures/evaluation_gene_scatter.png` | Predicted against observed, pooled over perturbations |
| `figures/top_genes_{{ input }}.svg` | Per-prediction gene figure. Written for targeted runs, capped at 100 files |
| `tables/screen_ranking.csv` | The prediction run's own ranking, as in the predict mode |
| `predictions/predictions.h5ad` | Mean residual per gene per prediction, sparse |
| `README.md` | What each file holds, and the caveats that apply to anything built from it |
| `provenance.json` | Everything needed to reproduce the run: pipeline version, container digests, model revision, decoder identity and every parameter |

Open `evaluation/summary.json` first and read `median_delta_vs_baseline`: how
much the model's centred log-fold-change correlation exceeds what the decoder's
mean shift alone achieves. (`median_pearson_delta_residual` is the correlation
on the residual itself, which is a different quantity.) Check `n_predictions`
and the two `n_arms_` counts beside it before reading too much into the median:
arms below the cell minimum are not in it. At or below zero the model added
nothing over its own mean shift for this data,
and a prediction run on the same system would not be worth the GPU time.
`evaluation/per_perturbation_metrics.csv` then shows which perturbations carry
the result and which drag it down.

If the result is poor and your assay is far from any built-in decoder's
training data, **Train Expression Decoder (CellGemma)** fits a decoder to this
same screen; evaluating again with that decoder is the fair comparison.

<details markdown>
<summary>Technical Details</summary>

**Workflow Repository**: the Cirro workflow runs the CellGemma model from
[huggingface.co/google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b),
revision `6212145e0131d3744171739ea5232afc6aaa7c76`, in mode `evaluate`.

Both arms are pseudobulked the same way, then normalized to the decoder's
library depth and `log1p`-transformed, so the observed and predicted values
are on one scale. The observed log fold change is the perturbed arm's mean
pseudobulk minus the control arm's, so a difference in cell-state composition
between the two arms is read as part of the perturbation effect; keep that in
mind when the arms were collected separately. The predictions are produced by
the same chain the
predict mode runs, from the control arm only — no observed perturbed cell
reaches the model.

**Citations:**

- Wang, Mahmoudieh et al. Predicting Transcriptional Responses to Diverse Perturbations with CellGemma. _Google DeepMind technical report_, 2026-12-01. [cellgemma-report.pdf](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf)

The sentences CellGemma uses to describe gene and cytokine perturbations derive
from the STRING protein-protein association database (Szklarczyk et al.,
*Nucleic Acids Research* 51(D1):D638-D646, 2023; <https://string-db.org>), used
under CC BY 4.0. Google DeepMind transformed STRING's interaction records into
those sentences; the STRING release used is not disclosed. STRING is credited as
a data source, which does not imply endorsement by the STRING Consortium. Also
cite the source dataset of whichever decoder you used; it is named in
`provenance.json`.

</details>
