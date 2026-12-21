# nf-cellgemma

Nextflow pipelines that run Google DeepMind's [CellGemma](https://huggingface.co/google/cellgemma-e4b)
(`google/cellgemma-e4b`, Apache-2.0) on the Cirro platform, so users can
predict how human cells' gene expression changes after a drug, CRISPR
knockdown or activation, cytokine, or clinical treatment — from a handful of
targeted predictions up to screens of thousands of perturbations.

> Research use only. CellGemma outputs are computational hypotheses
> requiring laboratory validation; not for clinical diagnosis, patient
> care or medical decisions.
>
> This pipeline runs CellGemma, a model developed and released by Google
> DeepMind under the Apache License 2.0. "CellGemma" and "Gemma" are marks
> of Google LLC, used here only to identify the model this pipeline runs.
> This pipeline is not a Google product. Cirro is not affiliated with,
> endorsed by, or sponsored by Google.

## Status

Pre-release. All four processes have completed end to end on GPU, and the
unit tests below pass on CPU.

The one evaluation run against real observed data scored two Norman 2019
arms. KLF1 reached Pearson 0.40 against the observed residual, where the
mean-shift baseline reached 0.01; BAK1 reached nothing, on a list the model
ended after 14 genes. Two arms is not an accuracy claim, in either direction.

No cost or throughput figure anywhere in this repository is measured. They are
extrapolations from a single published data point, and they are marked as such
wherever they appear.

## What it does

CellGemma takes a **control profile** — pseudobulked, log1p-normalized
expression of unperturbed human cells — and a **perturbation description**,
and predicts the post-perturbation change in two stages:

1. **Generation (GPU).** The 8B backbone emits a ranked list of signed gene
   symbols (`+GENE` up, `-GENE` down), earlier meaning a larger change. This
   is the *residual* from the dataset's mean shift, not the total change.
2. **Decoding (CPU).** A small per-dataset MLP, the ExpressionDecoder, turns
   each called gene's rank into an expression shift in that dataset's units.
   Genes the model did not call get a residual of exactly 0, so predicted
   expression and total log-fold change follow deterministically from the
   residual, the control and the decoder's mean shift.

Four things to be accurate about in any document, UI string or output you
write:

- **Human only.** Mouse input is refused, and must be caught before gene
  symbols are uppercased — uppercased mouse symbols collide with human ones.
- **Pseudobulk in, pseudobulk out.** The model predicts the *average*
  response of a population. It says nothing about cell-to-cell variation.
- **Output is stochastic.** Runs use replicates (default 3, temperature 0.7).
  The SD across replicates is the model's own sampling variation, not
  biological variability.
- **Rank on the residual.** Every perturbation in a dataset shares that
  dataset's mean shift, so total log-fold change is dominated by it. Four
  mechanistically distinct drugs had top-50 Jaccard 0.03 on the residual but
  total-LFC Pearson 0.48–0.81. Compare perturbations on the residual; total
  LFC is only the absolute predicted state.

## Cirro processes

One repository, four processes. `main.nf` dispatches on a `mode` parameter
set as a constant in each process's `process-input.json`.

| Process ID | Name | Mode | GPU | Phase |
|---|---|---|---|---|
| `process-cirro-cellgemma-profiles-1-0` | Build Control Profiles (CellGemma) | `profiles` | no | 1 |
| `process-cirro-cellgemma-predict-1-0` | Predict Perturbation Responses (CellGemma) | `predict` | yes | 1 |
| `process-cirro-cellgemma-evaluate-1-0` | Evaluate Against Observed Data (CellGemma) | `evaluate` | yes | 2 |
| `process-cirro-cellgemma-train-decoder-1-0` | Train Expression Decoder (CellGemma) | `train_decoder` | no | 2 |

Phase 1 is split into two processes because building control profiles is
CPU-only and cheap, and users should see gene coverage and QC before paying
for GPU time. A profiles dataset then becomes a reusable parent for many
prediction runs.

Phase 2 adds evaluation against a user's own observed perturbation data and
custom decoder training. They share most of their code — evaluate's
observed-pseudobulk and perturbation-mapping work is most of what
train-decoder needs — so they are built and tested together. Phase 2 here is
a release designation, not a statement about what exists: both have working
implementations, unit tests, and a completed run each.

GPU access on Cirro is opt-in per project, and GPU tasks must route to the
GPU queue (`PW_GPU_JOB_QUEUE`), which the `gpu` label in
[`conf/base.config`](conf/base.config) sets.

## Decoders

A decoder sets the *units*, not the biology: it re-scales a ranked gene list
into expression values at one dataset's library depth and gene set. It cannot
teach the backbone a biology it never learned.

Ten decoders are hosted and all ten are offered in the form. `parse` is not
distributed (CC BY-NC source data), and `l1000` and `tisch` are not hosted
either: their normalization has no library-depth value to apply to user
profiles, so nothing in the form could reach them anyway. Gene lists are
**not** interchangeable (union 20,331, intersection 9,235), seven have
mixed-case keys, and both sides of every lookup must be uppercased or genes
drop silently. `DECODERS` in
[`bin/cellgemma_kit/constants.py`](bin/cellgemma_kit/constants.py) is the
table.

**The `parse` decoder is absent.** It is a PBMC cytokine decoder derived from
the Parse 10M PBMC dataset, which is licensed CC BY-NC 4.0, so Cirro does not
distribute it — not the weights and not its `mean_delta_global.json`, which
is needed to build a prompt, so the parse context is unavailable rather than
merely un-decodable. Users who are entitled to the data can supply their own
copy through the `custom_decoder` parameter, which takes a directory holding
`config.json`, `model.safetensors` and `mean_delta_global.json`. For most PBMC
cytokine work the `dong` decoder covers the same perturbation class and is
offered.

## Repo layout

```
cellgemma-nf/
  main.nf                      # dispatch on params.mode
  nextflow.config              # params, profiles (test, local_gpu), offline env flags
  nextflow_schema.json
  conf/base.config             # labels: process_low, process_medium, gpu
  modules/local/               # validate_perturbations, build_profiles, load_controls,
                               # build_prompts, generate (GPU), decode_score, aggregate,
                               # explorer; evaluate and train_decoder in phase 2
  bin/                         # the only directory Nextflow stages into a task
    cg_*.py                    # entry-point scripts, one per module
    cellgemma_kit/             # vendored from cellgemma-mlx; see NOTICE
    cellgemma_cirro/           # original: Cirro inputs and outputs, decoder resolution,
                               # scoring, table writing, decoder training
  assets/explorer/             # Explorer static-site template (no CDN, no build step)
  cirro/<process>/1.0/         # Cirro process configs, one directory per process
  containers/                  # Dockerfiles for the two images; see containers/README.md
  docs/catalog/                # one page per process, for the documentation site
  tests/                       # pytest unit tests + nf-test
  pytest.ini                   # puts bin/ on the path
  third_party/cellgemma-mlx/   # upstream LICENSE
  LICENSE  NOTICE  THIRD_PARTY_LICENSES.md
```

The split between the two Python packages is the one that matters.
`cellgemma_kit` owns the model's own semantics — prompt format, decoder
arithmetic, normalization — and is vendored, so changes to it carry a notice
obligation (see below). `cellgemma_cirro` is original work and owns
everything around the model: reading the file types Cirro's upstream
pipelines produce, resolving decoders including user-supplied ones, writing
outputs the portal and a browser can read, and training a decoder.

`cellgemma_kit` is vendored rather than installed, because upstream
`cellgemma-kit` declares `mlx-lm` as an unconditional dependency and MLX is
Apple-silicon only. Both packages are staged by Nextflow rather than baked
into a container image, so they version with the pipeline.

They live *inside* `bin/` because that is the only directory Nextflow stages
into a task, and because Python puts the running script's own directory first
on `sys.path` — so the entry points import them with no path manipulation and
no `PYTHONPATH`. Held anywhere else in the repo they are present in a
checkout and absent from every task, which fails in the worst way: the test
suite passes and nothing runs on AWS Batch.

## Running the test profile locally

The test profile uses the mock backend and bundled fixtures, so it needs no
GPU and no staged model weights.

```bash
nextflow run . -profile test,docker --outdir results/
```

To run the real GPU path on a workstation with a 24 GB GPU, stage the
references first and use the `local_gpu` profile:

```bash
export CELLGEMMA_ASSETS_DIR=/path/to/cellgemma/e4b-6212145e/assets
export CELLGEMMA_MODEL_DIR=/path/to/cellgemma/e4b-6212145e/model
nextflow run . -profile local_gpu,docker --mode predict --outdir results/
```

Both directories come from the hosted reference copy described in spec
section 6.2. The CPU steps need only `assets/` (about 150 MB); `model/` is
15.6 GB and is staged by GPU tasks alone.

## Running the pytest suite

`pytest.ini` puts `bin` on the path and points at `tests/`, so from the
repository root:

```bash
python -m pytest -v
```

Two groups of tests skip rather than fail when their inputs are absent:

- Tests that compare the NumPy decoder against the PyTorch reference from the
  model card skip if `torch` is not installed. The CPU container image has a
  CPU-only `torch` build, because the decoder-training step needs it, so
  these tests run there; install `torch` in your development environment to
  run them locally.
- Tests that use the real helper files take the `real_store` fixture, which
  skips unless `CELLGEMMA_ASSETS_DIR` points at a staged copy of the assets:

```bash
CELLGEMMA_ASSETS_DIR=/path/to/assets python -m pytest -v
```

`tests/test_reference_assets.py` is the part that cannot be faked. Every
other test runs against random weights and invented gene names, which proves
the arithmetic and the plumbing but says nothing about whether this pipeline
builds the prompt CellGemma was trained on. It reads the published files and
checks the two documented reference prompts tokenize to exactly 4,128 and
4,484 tokens, that the bundled controls carry their training sentences, and
that all ten offered decoders load with uppercase gene lists. It needs the
~145 MB of helper files, not the weights, and no GPU.

In the CPU container:

```bash
docker run --rm -v "$PWD:/w" -w /w cirrobio/cellgemma-tools:<tag> python -m pytest -v
```

The CPU image carries the same pinned packages the pipeline runs with, so a
pass there is the closest thing to a pass on Batch.

## Running the pipeline without a GPU

`tests/fixtures.py` stages a synthetic assets directory — random decoder
weights, 300 genes named `GENE000`..`GENE299`, three control cells and a
word-level tokenizer — and a small counts matrix. Nothing it produces is a
CellGemma prediction; it exists so the Nextflow wiring can be exercised
without the 15.6 GB of weights or a GPU.

```bash
python tests/fixtures.py
```

`GENERATE` then runs `cg_generate.py --mock`, so the `gpu` label costs
nothing. Each mode in turn:

```bash
nextflow run . -profile test
```

```bash
nextflow run . -profile test --mode profiles --input tests/data/counts.h5ad --control_filter_column treatment --control_filter_values DMSO --group_by cell_line --outdir results-profiles
```

```bash
nextflow run . -profile test --mode train-decoder --input tests/data/counts.h5ad --perturbation_column treatment --control_value DMSO --library_depth 1543 --pseudobulk_k 20 --outdir results-train
```

```bash
nextflow run . -profile test --mode evaluate --input tests/data/counts.h5ad --perturbation_map tests/data/perturbation_map.csv --perturbation_column treatment --control_value DMSO --outdir results-eval
```

The decoder `train-decoder` writes can be fed straight back in as
`--custom_decoder results-train/decoder --library_depth 1543 --pseudobulk_k
20`, first to `profiles` and then to `predict`, which is the whole
custom-decoder path end to end.

Without `-profile docker` or `-profile singularity` these run on whatever
`python3` is first on `PATH`, so the dependencies have to be installed
locally. With a container engine they run in the images.

## Updating the pinned model revision

The pipeline pins one Hugging Face revision, currently
`6212145e0131d3744171739ea5232afc6aaa7c76`, staged at
`$.referencesBucketUri/cellgemma/e4b-6212145e/`. The revision is part of the
reference path, so a new revision is a new directory, not an overwrite — runs
of an older pipeline version keep working.

1. Download the new revision, excluding the three withheld decoders so they
   never reach the disk: `hf download google/cellgemma-e4b --revision <new>
   --exclude 'decoders/parse/*' --exclude 'decoders/l1000/*' --exclude
   'decoders/tisch/*' --local-dir <staging>`. Below huggingface_hub 0.34 the
   command is spelled `huggingface-cli download`.

   **One `--exclude` per pattern.** huggingface_hub 2.x reads `--exclude a b
   c` as `--exclude a` plus `b` and `c` as filenames to fetch, then discards
   the exclusion altogether — "Ignoring `--exclude` since filenames have been
   explicitly set", on stderr among the progress bars. A space-separated list
   therefore downloads the withheld decoders instead of skipping them. The
   0.x CLI accepted that spelling, so it is worth checking the result rather
   than trusting the command.
2. **Fetch by exclusion rather than pruning afterwards.** For `parse` that is
   the point: CC BY-NC data that is never retrieved is never staged and then
   deleted. `l1000` and `tisch` come from sources whose terms Cirro could not
   verify and no form reaches. This is a licensing requirement, not a
   preference.
3. Add the five notice files next to the copy: `LICENSE` (Apache-2.0),
   `README.md` (the model card, unmodified), `ATTRIBUTION.md`,
   `MODIFICATIONS.md`, and `SOURCE.txt` recording the Hugging Face URL, the
   revision, the download date and a sha256 for every file. The first four
   are maintained in this repository at `references/cellgemma/e4b-6212145e/`;
   take `LICENSE` from there and **not** from this repository's root, whose
   appendix carries a Fred Hutchinson Cancer Center copyright line that must
   not sit beside Google's weights.
4. Split the copy into `model/` and `assets/`, so CPU
   tasks stage about 150 MB rather than 15.6 GB. `assets/` includes a copy of
   `tokenizer.json` for CPU-side token counting; GPU tasks need `assets/` too,
   because the start-up smoke test builds its reference prompt from
   `controls_sample.json`.
5. Have it uploaded to the references bucket. There is no PR flow for bucket
   contents; on Cirro, email support@cirro.bio. Address it in the process
   configs as `$.referencesBucketUri`, which resolves per region.
6. Update `assets_dir` in all four processes' `process-input.json`, and
   `model_dir` in `predict` and `evaluate` — the two that load the weights.
7. Re-run `tests/test_reference_assets.py` against the new staging
   directory, then acceptance tests 8–9 on a GPU. If the tokenizer changed,
   the 4,128 / 4,484-token assertions are what will catch it; do not relax
   them to make a new revision pass — find out why the count moved.
8. Bump the pipeline version and record the new revision in `provenance.json`
   output and in the catalog pages' Technical Details block.

## Acceptance tests

These gate the phases; do not treat a phase as done until its tests pass.
The unit-level ones are in [`tests/`](tests/).

**Phase 0 (GPU, interactive, before any pipeline code is trusted)**

| # | What it proves |
|---|---|
| 8 | vLLM loads the model in BF16 and the start-up smoke test passes: the reference prompt is 4,128 tokens, and over 90 % of the output's whitespace-separated words are signed genes. Catches FP16 (which silently produces empty output), template and tokenizer errors. |
| 9 | Greedy vLLM matches greedy transformers on the same prompt: at least 60 of the top 64 genes shared, Spearman rho ≥ 0.95. Plus a throughput table across `max_num_seqs` and `n`, and whether `n=R` shares a prefill with prefix caching on and off. |

**Unit level (no GPU; need a staged copy of the helper assets)**

These read the published files, so they skip unless `CELLGEMMA_ASSETS_DIR` points at
a staged copy. The `test` workflow runs the rest of the suite on every push and pull
request; its `reference-assets` job stages the helper files and runs these, and is
triggered by hand because the download is around 150 MB.

| # | What it proves |
|---|---|
| 1 | Reference prompts tokenize to 4,128 and 4,484 tokens; exactly one `<bos>` (id 2); `<turn\|>` is id 106. |
| 2 | Bundled controls: `expm1(expression).sum()` equals the decoder's library depth to *relative* tolerance 1e-3; each `Source:` sentence has exactly 1,000 genes. |
| 3 | The NumPy `decoder_forward` matches a PyTorch `ExpressionDecoder` built from the model card to atol 1e-6, including the exponential bounding on negative shifts. |
| 4 | The chat template renders identically to `wrap_turn(prompt)`, token for token. |
| 5 | Replaying a published L4 BF16 sample through the decoder reproduces its top-100 table to atol 4e-7. |
| 6 | The `SamplingParams` built by the vLLM backend carry the toolkit's defaults: temperature 0.7, `top_k` 64, `top_p` 0.95. vLLM's own defaults differ, and omitting them silently changes the sampling distribution. |
| 7 | A renamed copy of the tahoe decoder routed through `custom_decoder` produces predictions identical to the built-in path. |

**Phase 1 (pipeline level)**

| # | What it proves |
|---|---|
| 10 | ~~A 200-row pilot screen at 1,024 and 8,192 tokens.~~ Withdrawn: `max_new_tokens` is 8,192 because the model card gives that as matching Google's evaluation setup. |
| 11 | Profiles from a real nf-core/scrnaseq h5ad reach coverage ≥ 0.9; mouse input fails with a clear message; a normalized matrix fails the raw-counts check; a `_raw_matrix.h5ad` filename is refused. |
| 12 | Perturbation validation: both inputs supplied fails; neither fails; an empty structured-input table fails clearly; a row whose prompt exceeds 16,384 tokens is rejected by name into `inputs/rejected.csv`; a bad `id` is rejected. |
| 13 | Resume: kill a run mid-screen and resume; seeds and outputs for completed shards are unchanged. This is what the stable `hash32` seed derivation buys — never use Python's `hash()`, which is salted per process. |
| 14 | The Explorer opens via Visualize → Web Viewer, and every table previews in the portal (under 50 MB). |
| 15 | The catalog pages in `docs/catalog/` satisfy the documentation site's own structure tests, including the check that a page's filename equals its anchor. |

## Containers

Two images, neither containing model weights. See
[`containers/README.md`](containers/README.md) for how to build, tag, push
and pin them.

The GPU image must exist as a *derived* image: the upstream
`vllm/vllm-openai` image sets `ENTRYPOINT ["vllm","serve"]`, and Nextflow on
AWS Batch supplies a command rather than an entrypoint, so the task script
would arrive as arguments to `vllm serve`. The derived image resets
`ENTRYPOINT []` and installs `procps`, which Nextflow's task wrapper needs for
`ps`.

## Licensing obligations this repo must keep meeting

CellGemma and Gemma 4 are plain Apache-2.0 — the Gemma Terms of Use and
Prohibited Use Policy cover only older models and do not apply. Offering the
pipeline is allowed, with obligations that have to stay met as the code
changes:

1. **`LICENSE`** — Apache-2.0, copyright Fred Hutchinson Cancer Center.
2. **`third_party/cellgemma-mlx/LICENSE`** — the upstream Apache-2.0 license
   as distributed with `robert-mcdermott/cellgemma-mlx`.
3. **`NOTICE`** — names the vendored upstream commit and carries a per-file
   change notice for everything under `bin/cellgemma_kit/`. Section
   4(b) of the Apache License requires modified files to say they were
   modified. **Update `NOTICE` in the same change that modifies, adds or
   removes a vendored file**, and keep each modified file's own in-docstring
   change notice in step with it.
4. **`THIRD_PARTY_LICENSES.md`** — runtime dependency licenses, each verified
   from its own project. Re-verify whenever a container pin changes.
5. **The research-use notice**, verbatim as quoted at the top of this file,
   in the pipeline docs, the run form and every run's outputs `README.md`.
6. **The citation** in docs and outputs: Wang, Mahmoudieh et al.,
   "Predicting Transcriptional Responses to Diverse Perturbations with
   CellGemma," Google DeepMind technical report, 2026-12-01. Also cite STRING
   (Szklarczyk et al. 2023), whose `kg_sentences.json` is CC BY 4.0, and the
   source dataset of whichever decoder a run used.
7. **No outbound telemetry.** The container images set `HF_HUB_OFFLINE=1`,
   `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`.
   The one network call the pipeline can make is the PubChem SMILES lookup,
   which is opt-in through `resolve_smiles_online` and sends compound names
   to NIH; it must stay off by default.
8. **`decoders/parse/` is never distributed** — not in this repo, not in a
   container image, not in the hosted reference copy.
9. The **hosted model copy** carries its own `LICENSE`, the unmodified model
   card as `README.md`, `ATTRIBUTION.md` and `SOURCE.txt`. That copy lives in
   the references bucket, not here, but the obligation is the pipeline's.

Every obligation above applies to running the model as this pipeline runs it:
inference only, on weights Google publishes, with no fine-tuning or further
training anywhere in the four processes. Adding a mode that trains or
fine-tunes the base model would be a different question, and should not be
added without checking these terms again.

This is not legal advice.

## Citation

> Wang, Mahmoudieh et al. "Predicting Transcriptional Responses to Diverse
> Perturbations with CellGemma." Google DeepMind technical report, 2026-12-01.
> https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf

## License

Apache License 2.0 — see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE) and
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
