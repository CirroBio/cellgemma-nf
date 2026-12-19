# Predict Perturbation Responses (CellGemma)

Predict how human cells' gene expression changes after a drug, CRISPR knockdown or
activation, cytokine, or clinical treatment, using Google DeepMind's CellGemma model. Run a
handful of targeted predictions or screen thousands of perturbations against your own control
cells, and rank them on genes you care about.

Research use only. CellGemma outputs are computational hypotheses requiring laboratory
validation; not for clinical diagnosis, patient care or medical decisions. CellGemma is a
Google DeepMind model licensed under Apache-2.0; Cirro is not affiliated with or endorsed by
Google.

## Before you run

- **GPU instances are not enabled by default.** Ask your project admin to raise the GPU vCPU
  limit, or the run will wait indefinitely. The first increase goes through an AWS quota
  request and takes 1-2 business days.
- **Pick the decoder that matches your assay and perturbation type.** A knockdown sent to a
  drug decoder produces nonsense. Gene lists and library depths differ between decoders and
  are not interchangeable. Use `norman` for CRISPRa pairs, `dong` for cytokine pairs and
  `emeraldbay` for drug combinations.
- **Build control profiles first.** Every run predicts against control profiles, so run
  **Build Control Profiles (CellGemma)** on your own unperturbed cells and pick that run here
  — the whole dataset, or its `controls/profiles` folder. Every profile in it is used, so one
  profile per cell line means one prediction per perturbation per line. A profile can only be
  used with the decoder it was built for. The
  model also ships 100 Tahoe A549 and 100 K562 example cells, but they are reference data
  rather than a dataset, so a Cirro run cannot descend from them; they are reachable only
  from the command line, with `--control_source bundled`.
- **Supply exactly one perturbation input.** Either fill in the Perturbations table or pick a
  CSV/TSV in Perturbation Table (file). The table is capped at 10,000 rows by Cirro; use the
  file for larger screens. The run fails if both or neither is given.
- **Give each perturbation a unique `id`** of up to 64 letters, digits, dots, underscores or
  hyphens. It appears in output file names and Explorer links.
- **Set readout genes** if you are screening. The first gene listed is what the screen
  ranking sorts on.
- **Budget the GPU time.** A 2,000-compound screen at 1,024 tokens x 3 replicates is on the
  order of $60-90 on an L4, and 8,192 tokens costs roughly 8x more than 1,024. These are
  estimates from a single third-party measurement, not measured on Cirro.
- **Nothing leaves the account by default.** The only outbound traffic is the optional
  PubChem SMILES lookup, which sends compound names to NIH servers. It is off unless you turn
  it on.

## Reading the results

- Open **Visualize -> Web Viewer** for the CellGemma Explorer, which has the run summary,
  the perturbation table, per-perturbation detail and the screen heatmap.
- Rank and compare perturbations on the **residual**, not on total LFC. Every perturbation in
  a dataset shares that dataset's mean shift, so total LFC values correlate even between
  mechanistically unrelated treatments.
- The spread across replicates is the model's own sampling variation, not biological
  variation. With one replicate there is no spread, and the `_t` and `_z` columns are blank.
- With 1,024 tokens most gene lists are truncated by design. `frac_truncated` records it; it
  is a cap, not an error.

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
