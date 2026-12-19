window.CG_CONTROLS = {
 "columns": [
  {
   "key": "profile_id",
   "label": "Profile",
   "type": "text"
  },
  {
   "key": "decoder",
   "label": "Decoder",
   "type": "text"
  },
  {
   "key": "n_cells",
   "label": "Cells",
   "type": "num",
   "digits": 0
  },
  {
   "key": "raw_library_size",
   "label": "Raw library size",
   "type": "num",
   "digits": 0
  },
  {
   "key": "target_depth",
   "label": "Target depth",
   "type": "num",
   "digits": 0
  },
  {
   "key": "decoder_genes_matched",
   "label": "Decoder genes matched",
   "type": "num",
   "digits": 0
  },
  {
   "key": "decoder_gene_coverage",
   "label": "Gene coverage",
   "type": "num",
   "digits": 3
  },
  {
   "key": "fraction_counts_in_decoder_genes",
   "label": "Counts in decoder genes",
   "type": "num",
   "digits": 3
  },
  {
   "key": "nonzero_genes",
   "label": "Non-zero genes",
   "type": "num",
   "digits": 0
  },
  {
   "key": "pass",
   "label": "Pass",
   "type": "text"
  },
  {
   "key": "fail_reasons",
   "label": "Fail reasons",
   "type": "text"
  }
 ],
 "rows": [
  [
   "A549_untreated",
   "tahoe",
   4821,
   6140,
   1543,
   19214,
   0.974,
   0.961,
   14203,
   "yes",
   ""
  ],
  [
   "MCF7_untreated",
   "tahoe",
   3996,
   5872,
   1543,
   19106,
   0.969,
   0.958,
   13877,
   "yes",
   ""
  ],
  [
   "HCT116_untreated",
   "tahoe",
   612,
   2210,
   1543,
   17884,
   0.907,
   0.918,
   9820,
   "yes",
   "low cell count (612 < 1000): profile is noisier than the others"
  ],
  [
   "PBMC_donor3",
   "tahoe",
   2410,
   1180,
   1543,
   12640,
   0.641,
   0.702,
   7415,
   "no",
   "decoder gene coverage 0.641 below the 0.80 threshold; library size far below the decoder target depth"
  ]
 ]
};
