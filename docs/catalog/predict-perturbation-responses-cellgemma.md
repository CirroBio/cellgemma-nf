### Predict Perturbation Responses (CellGemma)

[![Data Type](https://img.shields.io/badge/Data%20Type-CellGemma%20Predictions-blue)]()

Predicts how human cells' gene expression changes after a drug, CRISPR
knockdown or activation, cytokine, or clinical treatment, using Google
DeepMind's CellGemma model. Run a handful of targeted predictions or screen
thousands of perturbations against your own control cells, and rank them on
the genes you care about.

Use it to ask what a compound or a knockdown does to a given cell state, to
narrow a compound library down to the candidates worth testing, or to look
for pairs that act non-additively. Predictions are research hypotheses that
need laboratory validation.

Each prediction is made several times, because the model samples rather than
giving one fixed answer. The standard deviation reported across those
replicates is the model's own sampling variation — it is not biological
variability, and it is not an error bar on a measurement.

The model predicts the response of a pseudobulk profile: the *average*
response of a population of cells. It says nothing about how individual cells
differ from each other, and it covers human data only.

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
    This process needs a GPU, and whether your project can run one depends on
    how it was set up. Where the GPU queue is already enabled, a run is placed
    in minutes; where it is not, the run waits rather than failing, which looks
    the same as a slow queue. If a run has not started within about fifteen
    minutes, ask your project admin to confirm the GPU queue is enabled and has
    vCPU capacity, rather than waiting longer.

!!! tip
    When comparing perturbations against each other, rank them on the
    **residual**, not on total log-fold change. Every perturbation measured in
    one dataset shares that dataset's average shift, so total log-fold change
    is dominated by it and makes unrelated perturbations look alike. In one
    published comparison, four mechanistically distinct drugs shared only 3 %
    of their top-50 residual genes while their total log-fold changes
    correlated at 0.48 to 0.81. Total log-fold change is the right number for
    the absolute predicted state of the cell; the residual is the right
    number for telling perturbations apart.

**Inputs**

- Control Profiles (CellGemma) — a dataset from **Build Control Profiles
  (CellGemma)**, holding the cells you want to predict against. Required: the
  run descends from it, which is how Cirro records what the predictions were
  made against.
- Table (CSV/TSV) — a perturbation table, for screens larger than 10,000
  rows or for a table you already have in a project. For smaller runs you can
  type or paste the table directly into the form instead.

**Parameters**

- *Perturbations* — the table of perturbations to predict, filled in on the
  form or loaded from a project sheet. Up to 10,000 rows; above that, use
  *Perturbation Table (file)*. Columns are `id`, `type`, `name`, `smiles`,
  `concentration`, `unit`, `genes` and `text`. `type` is one of `drug`,
  `knockdown`, `activation`, `cytokine` or `clinical`. `id` must be unique
  and may contain only letters, digits, dots, dashes and underscores, because
  it is used in filenames and links.
- *Perturbation Table (file)* — a CSV or TSV holding the same columns, for
  larger screens. Supply this or *Perturbations*, not both.
- *Expression Decoder* — which dataset's units the predictions are expressed in. It must
  match your assay and your perturbation type: drug screens use `tahoe`,
  `emeraldbay` or `sciplex`; CRISPRi knockdowns use `k562`, `hepg2`, `jurkat`,
  `rpe1` or `vcc`; CRISPRa activation uses `norman`; cytokines use `dong`.
  Combination screens use `norman` for CRISPRa pairs, `dong` for cytokine
  pairs and `emeraldbay` for drug combinations. One decoder per run: do not
  mix perturbation types that belong to different decoders.
- *Custom Decoder Folder* — a directory holding `config.json`,
  `model.safetensors` and `mean_delta_global.json`, for a decoder you trained
  or obtained yourself. It overrides *Expression Decoder*, and needs control profiles
  built for that same custom decoder.
- *Control Profiles* — the cells to predict against, built by **Build Control
  Profiles (CellGemma)** for this run's decoder. Required. Pick the run's
  dataset, or its `controls/profiles` folder; either works, and the run uses
  every profile in it. Each perturbation is predicted against each profile, so
  a profiles run that grouped its cells by cell line produces one prediction
  per perturbation per line. If you want only some of them, run **Build Control
  Profiles** again with a narrower filter rather than trying to subset here.
  The model also ships 100 Tahoe A549 and 100 K562 example cells, but they
  are reference data rather than a dataset, so a Cirro run cannot descend
  from them; `--control_source bundled` reaches them from the command line.
- *Readout Genes* — the genes you want perturbations ranked on. The first one
  is the primary ranking readout.
- *Replicates* — how many times each prediction is sampled. The default is 3.
  More replicates give a steadier ranking and cost proportionally more.
- *Maximum Generated Tokens* — how far down the ranked gene list the model
  writes, at roughly two tokens a gene. The default is 8,192, about the top
  4,000 genes. Shorter settings run faster, but a gene the model never
  reached is reported the same way as one it considered and left unmoved, so
  prefer them only for a first pass where the strongest movers are the point.
- *Output Detail* — `auto` writes the targeted output set at 50 predictions
  or fewer and the screen output set above that. `targeted` adds per-replicate
  matrices and a figure per prediction; `screen` writes compact tables
  instead.
- *Write Per-Replicate Matrices* — keep the full expression matrix for every
  replicate. Switched off automatically above 10,000 predictions.
- *Predictions per GPU Task* — how the run is split across GPU tasks. Leave on
  automatic unless you are tuning.
- *Random Seed* — the base seed. The same seed, inputs and parameters give the
  same predictions.
- *Look Up Missing SMILES in PubChem* — off by default. When on, drug names without a
  structure are looked up at PubChem, which sends those names to NIH. Leave it
  off for confidential compound names and supply SMILES yourself.

**Outputs**

| File | Contents |
|------|----------|
| `index.html` | The CellGemma Explorer for this run. Open it with Visualize → Web Viewer |
| `tables/screen_ranking.csv` | One row per prediction, sorted by the primary readout's z-score. Written for screens |
| `tables/readout_scores.csv` | Per prediction and readout gene: mean and SD of log-fold change, mean residual, z-score, and whether the gene was called at all |
| `tables/top_genes.csv` | The most changed genes per prediction, up and down, with consensus rank, call frequency and residual |
| `tables/replicate_agreement.csv` | How much the replicates of each prediction agreed. Written for targeted runs |
| `tables/heatmap_long.parquet` | The heatmap's underlying values in long form, one row per prediction and gene, for loading into a dashboard |
| `tables/similarity.parquet` | Where each prediction sits in a PCA of the residual signatures, with its cluster |
| `tables/neighbors.parquet` | The ten predictions most similar to each one, by cosine similarity of the residual signature |
| `predictions/predictions.h5ad` | The full gene-by-prediction matrices: mean residual, its SD, and call frequency, plus the control vector and mean shift needed to derive total log-fold change |
| `inputs/perturbations.csv` | The perturbations as the pipeline resolved them, including canonicalized SMILES and expanded gene descriptions |
| `inputs/rejected.csv` | Any rows that were not run, named with the reason |
| `raw/generations/part-NNNN.jsonl.gz` | The model's raw output, one line per replicate, with its seed and the verbatim generated text. This is the record of truth for the run |
| `figures/screen_heatmap.png` | The strongest predictions against the most variable residual genes |
| `figures/similarity_map.png` | The residual-signature PCA as a scatter, one point per prediction |
| `figures/top_genes_{{ input }}.svg` | Per-prediction gene figure. Written for targeted runs, capped at 100 files |
| `README.md` | What each file holds, and the caveats that apply to all of them |
| `provenance.json` | Everything needed to reproduce the run: pipeline version, container digests, model revision, decoder identity, the exact sampling settings used and every parameter |

Open `index.html` with Visualize → Web Viewer first: it has the ranked
perturbation table, a detail page per perturbation and a screen heatmap, and
it needs no download. For a screen, `tables/screen_ranking.csv` is the same
ranking in a form you can sort and filter in the portal, or pull into your own
analysis. `predictions/predictions.h5ad` has the complete matrices when you
want to go further than the top genes.

Every table under `tables/` is written as Parquet, and as a CSV copy as well
when it is small enough to preview in the portal. Use the Parquet file for
anything you load into an analysis; it keeps the column types and is much
smaller for a large screen.

Readout scores marked as baseline-only mean the model never called that gene
for that perturbation, so its predicted change is exactly zero and the
z-score is left blank. That is a real answer — no predicted effect — not a
missing value.

<details markdown>
<summary>Technical Details</summary>

**Workflow Repository**: the Cirro workflow runs the CellGemma model from
[huggingface.co/google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b),
revision `6212145e0131d3744171739ea5232afc6aaa7c76`, in mode `predict`. Served with vLLM in
BF16 on a single 24 GB or larger GPU.

Prediction runs in two stages. The model first generates a ranked list of
signed gene symbols — the residual from the dataset's average shift, with
earlier genes changing more. A small per-dataset network, the expression
decoder, then turns each called gene's rank into an expression shift in that
dataset's units. Genes the model does not call have a residual of exactly
zero, so predicted expression and total log-fold change follow
deterministically from the residual, the control profile and the decoder's
mean shift. Log-fold changes are natural log.

A decoder sets the units, not the biology. It re-scales the ranked list into
expression values at one dataset's library depth and gene set; it cannot give
the model knowledge of a biology it was never trained on.

The `parse` decoder is not available. It derives from the Parse 10M PBMC
dataset, which is licensed CC BY-NC 4.0, so Cirro does not distribute it —
neither its weights nor the mean-shift file needed to build a prompt in that
context. If you are entitled to that data you can supply your own copy
through the *Custom Decoder Folder* parameter, together with control
profiles built for it. For most PBMC cytokine work the `dong` decoder covers
the same perturbation class and is offered here.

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
