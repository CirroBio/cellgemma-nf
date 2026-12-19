# Evaluate Against Observed Data (CellGemma)

Scores CellGemma on a perturbation screen you ran yourself. It builds observed pseudobulk log
fold changes from your control and perturbed arms, predicts the same perturbations, and
reports per-perturbation agreement against the dataset mean-shift baseline. This is the only
way to get a defensible accuracy number for CellGemma on your own system.

Research use only. CellGemma outputs are computational hypotheses requiring laboratory
validation; not for clinical diagnosis, patient care or medical decisions. CellGemma is a
Google DeepMind model licensed under Apache-2.0; Cirro is not affiliated with or endorsed by
Google.

## Before you run

- **GPU instances are not enabled by default.** Ask your project admin to raise the GPU vCPU
  limit, or the run will wait indefinitely. The first increase goes through an AWS quota
  request and takes 1-2 business days.
- **One file, both arms.** The input `.h5ad` must hold raw integer counts for human cells and
  contain the control arm as well as the perturbed arms. A normalized matrix is rejected, and
  so is mouse data.
- **Name the obs column and the control value** exactly as they appear in the file, for
  example `guide_identity` and `non-targeting`. For Cell Ranger multi with CRISPR Guide
  Capture, confirm the guide calls really are in obs before launching.
- **Fill in the Observed Label Mapping.** Every arm you want scored needs a row giving its
  observed label and the perturbation CellGemma should predict. Arms with no row are ignored,
  so a typo in a label silently drops that arm from the evaluation.
- **Keep the perturbation type and the decoder consistent.** Do not mix knockdowns and drugs
  in one run; each decoder covers a single perturbation class.
- **Budget the GPU time.** The run predicts every mapped arm, so cost scales with the number
  of rows times replicates in the same way as a prediction run.

## Reading the results

`evaluation/per_perturbation_metrics.csv` reports Pearson delta on the residual and on
mean-centered total LFC, Spearman, top-k overlap, sign agreement, and the same numbers for
the mean-shift baseline. **The comparison against the baseline is the number that matters**:
total LFC values correlate between unrelated perturbations because they share the dataset's
mean shift, so a high raw correlation alone says little.

## Citation

Wang, Mahmoudieh et al., "Predicting Transcriptional Responses to Diverse Perturbations with
CellGemma," Google DeepMind technical report, 2026-12-01.
<https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf>

Gene descriptions derive from the STRING protein-protein association database (Szklarczyk et
al., *Nucleic Acids Research* 51(D1):D638-D646, 2023, <https://string-db.org>), used under CC
BY 4.0; Google DeepMind transformed STRING's interaction records into the sentences the
prompts use, and the STRING release used is not disclosed. Credit as a data source does not
imply endorsement by the STRING Consortium. Cite the source dataset of the decoder you used;
it is named in the run's `provenance.json`.
