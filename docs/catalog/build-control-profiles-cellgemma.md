### Build Control Profiles (CellGemma)

[![Data Type](https://img.shields.io/badge/Data%20Type-CellGemma%20Control%20Profiles-blue)]()

Turns your own unperturbed single-cell data into control profiles that
CellGemma can use as the starting state for a prediction. It selects the
control cells, pseudobulks them, matches your gene symbols to the decoder's
gene list, normalizes to that decoder's library depth, and reports how much
of the decoder's gene list your data actually covers.

Run this before **Predict Perturbation Responses (CellGemma)** whenever you
want predictions on your own cells rather than on the bundled A549 and K562
controls. It runs on CPU only and is inexpensive, which is the point: you can
see the gene coverage and QC for your data before spending GPU time on a
prediction run. One profiles dataset can be reused as the input to as many
prediction runs as you like.

A profile is built for one decoder, and records which decoder that was. A
prediction run can only use profiles built for the decoder it is running, so
pick every decoder you expect to use here — the form accepts several, and
writes one profile set per decoder.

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

A single-cell dataset holding raw counts for unperturbed cells. Any of:

- Single Cell RNA-Seq (nf-core/scrnaseq) — pick a `_filtered_matrix.h5ad` or
  `_cellbender_filter_matrix.h5ad` file. A `_raw_matrix.h5ad` file is refused:
  it contains empty droplets as well as cells.
- Cell Ranger (gene expression, multi, or flex) — pick a
  `filtered_feature_bc_matrix.h5` file.
- Uploaded single-cell data — an `.h5ad` file with raw counts.
- Azimuth cell-type annotation — useful when you want one profile per
  annotated cell type.

**Parameters**

- *Single-Cell Counts* — the file to read, picked from the dataset above.
- *Expression Decoders* — which decoders to build profiles for. Choose the decoder that
  matches your assay and perturbation type: drug screens use `tahoe`,
  `emeraldbay` or `sciplex`; CRISPRi knockdowns use `k562`, `hepg2`, `jurkat`,
  `rpe1` or `vcc`; CRISPRa activation uses `norman`; cytokines use `dong`.
- *Custom Decoder Folder* — a directory holding `config.json`,
  `model.safetensors` and `mean_delta_global.json`, if you are using a
  decoder you trained or obtained yourself rather than a built-in one.
- *Library Depth (S)* and *Pseudobulk Cells (k)* — required with a custom decoder, and
  ignored otherwise. Both come from the data the decoder was trained on.
- *Control Filter Column* and *Control Filter Values* — the cell metadata
  column that marks unperturbed cells, and the values that count as
  unperturbed (for example `treatment` and `DMSO`). Only matching cells are
  used.
- *Group By* — the cell metadata columns that define one profile each, for
  example sample, or sample and cell type.
- *Profile Mode* — `pool` builds one profile per group. `micro` builds many
  small pseudobulks of a few cells each, drawn at random, which can be used as
  replicate controls in a prediction run. `kmeans` builds the same small
  pseudobulks but groups similar cells together, so each profile describes a
  sub-population rather than a random draw; this is how the technical report
  built its own micro-pseudobulks.
- *Cells per Micro-Pseudobulk* — how many cells go into each profile in
  `micro` and `kmeans` modes. The default follows the decoder.
- *Minimum Cells per Profile* — profiles below this are rejected. The default
  is 50; profiles under 200 cells are flagged as a warning.
- *Gene Symbol Column* — the gene metadata column holding HGNC symbols. Leave
  blank to detect it automatically.
- *Counts Layer* — the layer holding raw counts, if they are not in the main
  matrix.

**Outputs**

| File | Contents |
|------|----------|
| `index.html` | The CellGemma Explorer for this run. Open it with Visualize → Web Viewer |
| `controls/control_qc.csv` | One row per profile: cell count, library size, decoder gene coverage, pass or fail and the reason |
| `controls/gene_mapping.csv` | One row per decoder gene, and whether your matrix contained it. Use it to tell a low coverage score caused by Ensembl IDs from one caused by a narrow panel |
| `controls/profiles/{{ input }}.json` | One profile, in the form a prediction run reads. One file per group |
| `controls/control_profiles.h5ad` | log1p-normalized profiles for one decoder — the first alphabetically when several were built, since their gene lists differ. The per-decoder JSON files under `controls/profiles/` are the complete set |
| `controls/profile_correlation.csv` | Correlation between profiles, for spotting a group that does not belong |
| `README.md` | What each file holds, and the caveats that apply to anything built from it |
| `provenance.json` | Everything needed to reproduce the run: pipeline version, container digests, model revision, decoder identity and every parameter |

Open `controls/control_qc.csv` first and check the `decoder_gene_coverage`
column. Coverage above 0.9 is what a clean human sample should reach. Below
0.7 the run warns, and below 0.5 it fails — almost always because the gene
column held Ensembl IDs rather than symbols, which you can confirm in
`controls/gene_mapping.csv`.

Once the QC looks right, run **Predict Perturbation Responses (CellGemma)** on
this dataset and pick the profile JSON files you want to predict against in
*Control Profiles*.

<details markdown>
<summary>Technical Details</summary>

**Workflow Repository**: the Cirro workflow runs the CellGemma model from
[huggingface.co/google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b),
revision `6212145e0131d3744171739ea5232afc6aaa7c76`, in mode `profiles`.

Preprocessing follows the order CellGemma was trained with, which is not
interchangeable: raw counts, then pseudobulk by summing over the cells in a
group, then subset to the decoder's gene list, then normalize each profile to
that decoder's target library depth, then natural `log1p`. Gene symbols are
checked for mouse-style capitalization before being uppercased, and duplicate
symbols are summed.

The `parse` decoder is not available. It derives from the Parse 10M PBMC
dataset, which is licensed CC BY-NC 4.0, so Cirro does not distribute it —
neither its weights nor the mean-shift file needed to build a prompt in that
context. If you are entitled to that data you can supply your own copy
through the *Custom Decoder Folder* parameter. For most PBMC cytokine work
the `dong` decoder covers the same perturbation class and is offered here.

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
