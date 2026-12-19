# Build Control Profiles (CellGemma)

Turns your own unperturbed cells into CellGemma-ready control profiles. CPU only, and cheap:
run it first so you can check gene coverage and QC before paying for GPU time in **CellGemma -
Predict Perturbation Responses**. The profiles it writes are reusable across many prediction
runs.

Research use only. CellGemma outputs are computational hypotheses requiring laboratory
validation; not for clinical diagnosis, patient care or medical decisions. CellGemma is a
Google DeepMind model licensed under Apache-2.0; Cirro is not affiliated with or endorsed by
Google.

## Before you run

- **The input must hold raw integer counts** for **human** cells. An already-normalized
  matrix is rejected, and so is mouse data, which CellGemma does not support.
- **From nf-core/scrnaseq, pick the filtered matrix**, `*_filtered_matrix.h5ad` or
  `*_cellbender_filter_matrix.h5ad` - never `*_raw_matrix.h5ad`. The run refuses the raw one.
- **Check where your gene symbols live.** nf-core/scrnaseq writes Ensembl IDs into
  `var_names` and the symbols into `gene_symbols` (Cell Ranger aligner) or `gene_symbol`
  (STARsolo, kallisto), so set Gene Symbol Column for that input. 10x `.h5` files carry
  symbols already. Coverage below 0.7 is a warning and below 0.5 fails - almost always
  because the symbols were not found.
- **Pick every decoder you plan to predict with.** One profile set is built per decoder,
  because each has its own gene list and library depth, and a profile can only be used with
  the decoder it was built for.
- **Select only unperturbed cells** with Control Filter Column and Control Filter Values, for
  example `treatment` = `DMSO`, and split them with Group By (`sample`, `cell_type`) if you
  want a profile per group.
- **With a custom decoder you must give Library Depth and Pseudobulk Cells**; a custom
  decoder publishes neither. The profile records the decoder's checksum, so it will only be
  accepted by a prediction run using that same decoder folder.
- **Aim for enough cells per profile.** A pooled profile below 50 cells fails and one below
  200 is flagged. There is no published minimum; these are conservative defaults.

## What you get

`controls/control_profiles.h5ad` with the normalized pseudobulk matrix,
`controls/profiles/<profile_id>.json` (the files you pick in a prediction run),
`controls/control_qc.csv` with per-profile cell counts and decoder gene coverage,
`controls/gene_mapping.csv` and `controls/profile_correlation.csv`. Open **Visualize -> Web
Viewer** for the control QC page.

## Citation

Wang, Mahmoudieh et al., "Predicting Transcriptional Responses to Diverse Perturbations with
CellGemma," Google DeepMind technical report, 2026-12-01.
<https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf>
