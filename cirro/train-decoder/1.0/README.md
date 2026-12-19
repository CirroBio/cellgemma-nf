# Train Expression Decoder (CellGemma)

Trains a replacement ExpressionDecoder on your own perturbation screen, so CellGemma's ranked
gene lists are turned into expression values on your platform's library depth and gene set.
CPU only and a matter of minutes: the 8B backbone is never run.

**A decoder fixes the units, not the biology.** It re-scales ranked gene lists into your
assay's numbers; it cannot teach the backbone a response it never learned. For a context far
from CellGemma's ten training datasets you get correctly scaled values over a possibly wrong
ranking.

Research use only. CellGemma outputs are computational hypotheses requiring laboratory
validation; not for clinical diagnosis, patient care or medical decisions. CellGemma is a
Google DeepMind model licensed under Apache-2.0; Cirro is not affiliated with or endorsed by
Google.

## Before you run

- **You need a perturbation screen, not just control cells.** The input `.h5ad` must hold raw
  integer counts for human cells, with both the control arm and the perturbed arms in one
  file. The run fails below roughly 20 perturbations, or where a condition yields fewer than
  3 pseudobulks.
- **Name the obs column and the control value** exactly as they appear in the file, for
  example `guide_identity` and `non-targeting`.
- **Set the context column** (donor, cell line, cell type) when your screen spans more than
  one, so per-context means are computed separately.
- **Hold something out.** The fidelity check on held-out perturbations is the only evidence
  the decoder is usable. Google reports Pearson r of at least 0.69 and R-squared up to 0.97
  on their held-out splits; compare yours against that.
- **Check the gene-overlap warning.** If your gene list overlaps CellGemma's training genes
  by less than 0.5, the decoder's output will be scaled correctly but ranked on genes the
  model was never asked about.
- **Before training a decoder, check whether an existing one already fits.** `dong` covers
  PBMC cytokines, single and combined, and is already offered. Training is the right answer
  when your assay's depth or gene panel genuinely differs, or when you need a context Cirro
  does not host.

## Using the result

The run writes `decoder/config.json`, `decoder/model.safetensors` and
`decoder/mean_delta_global.json` - the exact three-file layout the Custom Decoder Folder
input consumes. To use it:

1. Run **Build Control Profiles (CellGemma)**, picking this `decoder/` folder as the custom
   decoder, and give it the Library Depth and Pseudobulk Cells this run reports.
2. Run **Predict Perturbation Responses (CellGemma)** with the same `decoder/` folder and the
   profiles from step 1. A profile built for one custom decoder is rejected by any other.

Also written: `training_qc.csv`, `holdout_fidelity.csv` and `.png`, `gene_list.txt`,
`provenance.json`, and a README naming the dataset it was trained on.

## Citation

Wang, Mahmoudieh et al., "Predicting Transcriptional Responses to Diverse Perturbations with
CellGemma," Google DeepMind technical report, 2026-12-01.
<https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf>
