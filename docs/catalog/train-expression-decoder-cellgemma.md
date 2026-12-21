### Train Expression Decoder (CellGemma)

[![Data Type](https://img.shields.io/badge/Data%20Type-CellGemma%20Decoder-blue)]()

Fits a CellGemma ExpressionDecoder to your own perturbation screen. The
decoder is the small network that turns CellGemma's ranked gene list back into
expression values; training one on your data makes predictions come back in
your assay's units and over your gene set, rather than those of whichever
public dataset the built-in decoders were fitted to.

Run this when no built-in decoder matches your system: an assay or tissue none
of them covers, a gene panel they do not span, or a perturbation class with no
decoder Cirro distributes — the `parse` cytokine decoder in particular, whose
source data is licensed CC BY-NC and so cannot be redistributed. The result is
a folder you pass to **Build Control Profiles (CellGemma)** and **Predict
Perturbation Responses (CellGemma)** as *Custom Decoder Folder*.

This is the cheapest mode in the set, and the only one that needs no GPU: the
CellGemma backbone is never loaded, because the decoder is trained on the
observed data alone, from gene ranks rather than from anything the model
generates. How long it takes scales with the size of the dataset and the
number of perturbations in it.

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

The screen needs at least 20 perturbed conditions with at least three
pseudobulks each. Below that the decoder fits the few perturbations it saw
rather than the relationship between rank and effect size, and the run is
refused rather than producing a decoder that looks trained.

**Parameters**

- *Observed Perturbation Screen* — the file to read, picked from the dataset
  above.
- *Perturbation Column* — the cell metadata column naming the perturbation
  applied to each cell, for example `guide_identity` or `treatment`.
- *Control Value* — the value in that column marking unperturbed cells, for
  example `non-targeting` or `DMSO`.
- *Library Depth (S)* — the count depth each pseudobulk is normalized to
  before `log1p`. Leave blank to use this dataset's median pseudobulk library
  size, which is recorded in the decoder's `config.json` and must be given
  again whenever the decoder is used.
- *Pseudobulk Cells (k)* — cells per micro-pseudobulk. 3 matches the genetic
  and cytokine screens CellGemma was trained on; raise it for sparser chemical
  screens.
- *DEG Wilcoxon Threshold* — the score above which a gene counts as
  differentially expressed and enters the training sequences. Lower values
  admit more genes and more noise. The default, 3.7, is the value used for
  CellGemma's own training data.
- *Held-Out Perturbations* — perturbation labels to keep out of training and
  use for the fidelity check. Leave blank and no holdout is measured: the run
  still produces a decoder, but nothing tests whether it generalizes.
- *Gene Symbol Column* — the gene metadata column holding HGNC symbols. Leave
  blank to detect it automatically.
- *Counts Layer* — the layer holding raw counts, if they are not in the main
  matrix.

**Outputs**

| File | Contents |
|------|----------|
| `decoder/config.json` | The decoder's architecture and the library depth and pseudobulk size it was trained with. Both are needed every time the decoder is used |
| `decoder/model.safetensors` | The trained weights. Their sha256 is the decoder's identity, so a renamed copy is still recognized as the same decoder |
| `decoder/mean_delta_global.json` | The dataset-wide mean shift per gene, which a prompt's baseline is built from |
| `decoder/gene_list.txt` | The genes this decoder covers, in order |
| `decoder/README.md` | What the decoder was trained on and how to use it |
| `training_qc.csv` | One row per condition: pseudobulks used, differentially expressed genes found, training instances contributed |
| `holdout_fidelity.csv` | How well the decoder reconstructs held-out perturbations it never saw. Written only when *Held-Out Perturbations* was filled in |
| `provenance.json` | Everything needed to reproduce the run: pipeline version, container digests, and every parameter |

Open `holdout_fidelity.csv` first, and read the `pearson_delta` column. It is
the only output that says whether the decoder learned anything: it reconstructs
perturbations kept out of training, so a good number there is not a restatement
of the fit. Ignore `pearson_expression` and `r2_expression` for that judgement —
both are dominated by the baseline expression shared between the observed and
predicted vectors, and sit near 1 even for a decoder that predicts nothing. Then check
`training_qc.csv` for conditions that contributed few instances — usually arms
with too few cells, or with no genes above the DEG threshold.

To use the decoder, run **Build Control Profiles (CellGemma)** on this dataset
with *Custom Decoder Folder* set to `decoder/`, and give the same *Library
Depth (S)* and *Pseudobulk Cells (k)* that `decoder/config.json` records. Then
run **Predict Perturbation Responses (CellGemma)** against those profiles with
the same decoder folder. **Evaluate Against Observed Data (CellGemma)** with
this decoder is the fair comparison against a built-in one.

<details markdown>
<summary>Technical Details</summary>

**Workflow Repository**: the Cirro workflow runs the CellGemma model from
[huggingface.co/google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b),
revision `6212145e0131d3744171739ea5232afc6aaa7c76`, in mode `train-decoder`. The decoder architecture follows the CellGemma
technical report, section M.1.3: 12 rank and context features plus the control
baseline, batch normalization, three 32-unit ReLU layers, and a non-negative
exponential bound on the predicted change so expression can never be driven
below zero.

Training uses the report's asymmetric mean squared error, which penalizes
overprediction fifty times as heavily as underprediction, with Adam at
learning rate 1e-3, batches of 4,096 gene-level instances, for one epoch.
Perturbed pseudobulks are paired with control pseudobulks by optimal transport
within a context before the log fold change is taken. The CellGemma backbone
is not loaded at any point and no GPU is used.

A decoder trained here is identified by the sha256 of its weights rather than
by a name, so a profile built for one decoder cannot be silently reused with
another, and the library depth it was trained with cannot be changed between
runs.

**Citations:**

- Wang, Mahmoudieh et al. Predicting Transcriptional Responses to Diverse Perturbations with CellGemma. _Google DeepMind technical report_, 2026-12-01. [cellgemma-report.pdf](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf)

</details>
