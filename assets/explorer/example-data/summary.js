window.CG_SUMMARY = {
  "schema_version": 1,
  "mode": "predict",
  "run_name": "example-a549-mcf7-drug-panel",
  "generated_utc": "2026-12-06T11:42:07Z",
  "pipeline_version": "nf-cellgemma 0.1.0-example",
  "decoder": "tahoe",
  "decoder_description": "Single-cell drug screen across ~50 cancer lines (Tahoe-100M). Drug perturbations, 19,720 genes, library depth 1,543.",
  "n_predictions": 12,
  "n_controls": 2,
  "n_perturbations": 6,
  "replicates": 3,
  "max_new_tokens": 1024,
  "readout_genes": [
    "MYC",
    "CDKN1A",
    "HMOX1"
  ],
  "output_detail": "screen",
  "pages": [
    "overview",
    "table",
    "detail",
    "heatmap",
    "controls",
    "methods"
  ],
  "provenance": {
    "model_id": "google/cellgemma-e4b",
    "revision": "0f3b1c9a7d4e5b2c8a1f6d3e9b7c4a2f8e5d1b6c",
    "vllm_version": "0.19.2",
    "gpu": "NVIDIA L4 24GB (g6.xlarge)",
    "seed": 7,
    "temperature": 0.7,
    "top_k": 64,
    "top_p": 0.95,
    "container_digests": {
      "cellgemma_vllm": "sha256:9c1b4f0a7e2d5638bb41ac90e7f3d2165a8c0bd4e931f7a26c5048db31fe9a77",
      "cellgemma_cpu": "sha256:4d7e2a91c05b3f86ad1240e9c7b5f318a26d0ef4931bc7520ae63d18fc045b92"
    }
  },
  "files": [
    {
      "path": "README.md",
      "bytes": 7412,
      "description": "What each file is, the caveats, the citation"
    },
    {
      "path": "index.html",
      "bytes": 1980,
      "description": "CellGemma Explorer (this page)"
    },
    {
      "path": "provenance.json",
      "bytes": 5240,
      "description": "Model revision, file hashes, sampling settings, container digests"
    },
    {
      "path": "inputs/perturbations.csv",
      "bytes": 1864,
      "description": "Resolved perturbations as sent to the model"
    },
    {
      "path": "raw/generations/part-0000.jsonl.gz",
      "bytes": 184320,
      "description": "One line per replicate, including the verbatim generated text"
    },
    {
      "path": "predictions/predictions.h5ad",
      "bytes": 1048576,
      "description": "Full gene x prediction residual matrix, SD and call-frequency layers"
    },
    {
      "path": "predictions/replicates.h5ad",
      "bytes": 2097152,
      "description": "One row per replicate: residual, LFC, predicted expression"
    },
    {
      "path": "tables/screen_ranking.csv",
      "bytes": 9216,
      "description": "One row per prediction, sorted by the primary readout z"
    },
    {
      "path": "tables/top_genes.parquet",
      "bytes": 46080,
      "description": "Top genes per direction plus the readout genes, long form"
    },
    {
      "path": "tables/readout_scores.csv",
      "bytes": 4096,
      "description": "Readout gene scores, long form"
    },
    {
      "path": "tables/replicate_agreement.csv",
      "bytes": 1536,
      "description": "Top-50 Jaccard, median list length and truncation per prediction"
    },
    {
      "path": "tables/neighbors.parquet",
      "bytes": 8192,
      "description": "Top 10 neighbours per prediction by residual Pearson"
    },
    {
      "path": "figures/screen_heatmap.svg",
      "bytes": 73728,
      "description": "Static copy of the heatmap on this site"
    }
  ],
  "warnings": [
    "This is synthetic example data for checking the Explorer template. The values are generated, not model output.",
    "frac_truncated is above 0.5 for 4 predictions: gene lists hit the 1,024-token cap, which is expected at this setting.",
    "Two readout genes were never called for some predictions and are reported as baseline only.",
    "This example lists \"controls\" in pages although its mode is \"predict\", so that every page can be checked from one dataset. A real predict run must not list it."
  ]
};
