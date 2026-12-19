# CellGemma Explorer template

Static site copied into every output dataset by the `EXPLORER` process. It opens through Cirro's
Visualize → Web Viewer, has no Cirro token and makes no API calls: every number it shows comes
from the JavaScript data files the pipeline writes beside it.

## Where the files go in the output dataset

The Web Viewer serves the dataset's root `index.html`, so the shell goes to the root and
everything else under `explorer/`:

```
<outdir>/index.html              <- assets/explorer/index.html, copied verbatim
<outdir>/explorer/app.css        <- assets/explorer/app.css
<outdir>/explorer/app.js         <- assets/explorer/app.js
<outdir>/explorer/data/*.js      <- written by the pipeline (contract below)
```

The paths in `index.html` and the shard path in `app.js` (`DATA_BASE`) are relative to the root
`index.html`. Do not place `index.html` inside `explorer/`, and do not rename `explorer/`.

`example-data/` in this template is a 12-prediction synthetic dataset for checking the template
without a run. It is not copied into output datasets. It lists `controls` in `pages` although its
`mode` is `predict`, so that all six pages can be opened from one dataset; a real predict run must
not do that. To open it:

```
mkdir -p /tmp/cg/explorer/data
cp assets/explorer/index.html /tmp/cg/
cp assets/explorer/app.css assets/explorer/app.js /tmp/cg/explorer/
cp -R assets/explorer/example-data/. /tmp/cg/explorer/data/
python3 -m http.server -d /tmp/cg 8000
```

## Data contract

Each file assigns one global and nothing else; the site loads them with `<script src>`, never
`fetch`, so a downloaded copy also opens from `file://`. Numbers should be written as JSON
numbers, not strings. Only `summary.js` is required — every other file may be absent.

### `data/summary.js` (required)

```js
window.CG_SUMMARY = {
  schema_version: 1,
  mode: "predict",                 // "predict" | "profiles"
  run_name: "...",
  generated_utc: "2026-12-06T11:42:07Z",
  pipeline_version: "nf-cellgemma 0.1.0",
  decoder: "tahoe",
  decoder_description: "...",      // one sentence for the Overview page
  n_predictions: 12, n_controls: 2, n_perturbations: 6,
  replicates: 3, max_new_tokens: 1024,
  readout_genes: ["MYC", "CDKN1A"],
  output_detail: "screen",         // "targeted" | "screen"
  pages: ["overview", "table", "detail", "heatmap", "controls", "methods"],
  provenance: { model_id, revision, vllm_version, gpu, seed, temperature,
                top_k, top_p, container_digests: { ... } },
  files: [{ path: "tables/top_genes.parquet", bytes: 46080, description: "..." }],
  warnings: ["..."]
};
```

`pages` is what decides the navigation. A page whose id is not in `pages` is hidden entirely and
its route falls back to the Overview; a page that *is* listed but whose data file fails to load
gets the "reload to renew access" panel instead. Write `pages` from what the run actually
produced:

| page id | needs | write it when |
|---|---|---|
| `overview`, `methods` | `summary.js` only | always |
| `table` | `table.js` | any predict run |
| `detail` | `table.js` + `pert/NNNN.js` | any predict run |
| `heatmap` | `heatmap.js` | `output_detail == "screen"` |
| `controls` | `controls.js` | `mode == "profiles"` only |

`provenance` is rendered as a flat key/value list, with one level of nesting shown inline, so
`container_digests` works but deeper structures will read poorly. `files` is rendered as plain
text: the sandbox blocks downloads and new tabs, so never emit links.

### `data/table.js` — one row per prediction

```js
window.CG_TABLE = {
  columns: [{ key: "prediction_id", label: "Prediction", type: "text" },
            { key: "MYC_z",         label: "MYC z",      type: "num", digits: 2 }],
  rows: [["panobinostat__A549_untreated__tahoe", 2.31], ...]
};
```

- `row[0]` **must** be the `prediction_id`; the detail route and the shard lookup both key off it.
- `type` is `"text"` or `"num"`; `digits` sets the displayed decimals (default 3). A bare string
  is also accepted in place of a column object, in which case the type is inferred from the data.
- `columns` order is the display order. Put the readout `_z` columns after the QC columns.
- Rows render through a windowed viewport, so 20,000 rows are fine; keep the file under ~4 MB.

### `data/pert/NNNN.js` — 100 predictions per shard

Shard number is `floor(rowIndex / 100)` where `rowIndex` is the row's position in
`CG_TABLE.rows`, zero-padded to four digits. The site injects the shard on demand and caches it,
so **the row order in `table.js` and the shard assignment must agree**.

```js
window.CG_REGISTER(0, {
  "panobinostat__A549_untreated__tahoe": {
    label, type, control_id, n_replicates, frac_truncated,
    jaccard_top50, median_list_length,
    up:   [[gene, consensus_rank, call_freq, residual_mean, residual_sd, lfc_mean], ...],
    down: [...same shape...],
    readouts: [{ gene, mean_lfc, sd_lfc, mean_residual, t, z,
                 baseline_only, frac_up, frac_down }],
    neighbors: [[prediction_id, pearson], ...],
    inputs: { name, smiles, concentration, unit, genes, text }
  }
});
```

- `up` is ordered most positive residual first, `down` most negative first. The chart draws the
  first 20 of each; ship 50 so the table stays useful if the chart cap changes.
- `baseline_only: true` marks a readout the model never called, so its residual is exactly 0 and
  its LFC comes only from the decoder mean shift. The site badges it.
- `inputs` is rendered as a key/value list; any extra keys are shown as well.

### `data/heatmap.js`

```js
window.CG_HEATMAP = { predictions: [...ids], genes: [...symbols], values: [[...residuals]] };
```

Rows are predictions, columns are genes, values are mean residuals. The colour scale is symmetric
around zero at the 98th percentile of `|value|`. Row and column labels are drawn when the cells
are large enough; above roughly 8,000 px of canvas the site truncates and says so, so downsample
to a few hundred predictions and a few dozen genes before writing this file.

### `data/controls.js`

```js
window.CG_CONTROLS = { columns: [...], rows: [[...]] };
```

Same column shape as `table.js`. Write it from `controls/control_qc.csv` and list `controls` in
`pages` only for `mode == "profiles"`.

## Constraints this template is built to

- Sandboxed iframe, no API, no auth token, no CDN, no build step, no npm, no framework.
  Plain ES2020, plain CSS, inline SVG, one canvas.
- Downloads, pop-ups and new tabs are blocked: no download buttons, no `target="_blank"`.
- Signed file access expires after about an hour. Any missing data file for a declared page shows
  a "reload the page to renew access" panel rather than a blank screen.
- Accessibility is part of the contract: keyboard-operable table and heatmap, visible focus rings,
  direction carried by `+`/`-` text as well as colour, an Okabe-Ito diverging palette, and a data
  table beside every chart. Keep that true for any change.

## Changing the template

- `app.js` is one IIFE with no dependencies. Run `node --check assets/explorer/app.js` after
  editing; there is no bundler to catch a syntax error before the run.
- Never interpolate pipeline values into HTML strings. Everything is built with `el()` and
  `textContent`, which keeps a perturbation name containing markup harmless.
- Keep the shipped total (`index.html`, `app.css`, `app.js`) under about 200 KB.
