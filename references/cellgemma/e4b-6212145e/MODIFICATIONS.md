# Modifications to the hosted copy of CellGemma

This file travels with Cirro's hosted copy of `google/cellgemma-e4b`. It exists so that
anyone reading that copy can tell, without comparing it against Hugging Face, how it
differs from what Google published.

**Upstream source**

| | |
|---|---|
| Repository | https://huggingface.co/google/cellgemma-e4b |
| Revision | `6212145e0131d3744171739ea5232afc6aaa7c76` |
| Upstream last modified | 2026-12-01T13:21:17Z |
| Licence | Apache License, Version 2.0 (`LICENSE`, alongside this file) |
| Download date and per-file sha256 | `SOURCE.txt`, alongside this file |

---

## 1. No file has been modified

Every file taken from Google is byte-for-byte identical to the file of the same name at the
revision above. Nothing has been converted, quantized, re-sharded, re-tokenized or
rewritten. `SOURCE.txt` records the sha256 of each file under `model/` and `assets/`, which
can be checked against the Hugging Face repository at the pinned revision.

The five files at the top of the tree are listed in section 4 and are not hashed.
`README.md` is Google's, reproduced unmodified; the other four are Cirro's own and have no
counterpart at that revision, so there is nothing upstream for them to be identical to.

Apache-2.0 §4(b) requires that modified files carry prominent notices stating they were
changed. No such notice appears anywhere in this copy, because no file was changed.

## 2. Three of the thirteen decoders are not here

Google publishes thirteen `ExpressionDecoder` directories. This copy carries ten. The
three below were deliberately left out, each for a different reason.

| Decoder | Source dataset | Why it is absent |
|---|---|---|
| `decoders/parse/` | Parse 10M PBMC | The source data is licensed CC BY-NC 4.0, which does not permit commercial use. Cirro hosts this copy as part of a commercial service, so the decoder weights and the mean-shift file derived from that data are not redistributed. Parse Biosciences sells a commercial licence; until Cirro holds one, or Google confirms that it does, this stays out. |
| `decoders/l1000/` | LINCS L1000 (Broad Institute) | The source terms could not be verified. Broad's own statements conflict: the FAQ indicates NIH-funded L1000 data is freely downloadable from GEO, while archived Broad licence text restricted access to a named research group, and `clue.io` is a paid environment for commercial users. The BSD-3-Clause label attached to this resource in some registries covers the algorithm code, not the data. |
| `decoders/tisch/` | TISCH2 clinical cohorts | The source terms could not be verified. TISCH2 aggregates 19 separate GEO accessions, each with its own submitter and its own potential claims, and `tisch.comp-genomics.org` was unreachable when this was checked on 2026-12-08. |

**On `parse` specifically:** "absent" is strictly accurate but "deleted" would not be. The
`decoders/parse/` directory is never downloaded when this copy is built, so it is not
staged and then removed — it never arrives. The upload procedure excludes all three
withheld decoders from the download itself rather than fetching thirteen and pruning.

**Why the backbone is here when `decoders/parse/` is not.** The model weights were
fine-tuned on Parse's data alongside nine other datasets, so the fair question is why one
artefact is withheld and the other is not. The two sit at different distances from the
data. `mean_delta_global.json` is a direct aggregate statistic of the Parse dataset — a
per-gene mean computed from the measured values, the artefact closest to being the data
summarised. The backbone weights are a joint product of ten datasets and several
pre-training corpora, trained through a process in which no one dataset's contribution is
separable. Withholding the former while carrying the latter tracks that difference. It is a
deliberate line rather than a half-measure, and it reduces exposure rather than eliminating
it: the backbone cannot be un-trained. The full reasoning, and the arguments against it,
are in the licensing notes kept with the pipeline.

**On `l1000` and `tisch`:** these two were previously staged and hidden from the run form.
They are now omitted from the hosted copy entirely. Hiding them from the form stopped users
selecting them; it did not stop Cirro redistributing artefacts derived from two sources
whose terms it cannot verify. Since neither decoder was selectable, removing the files
costs nothing a user could reach.

### What this means in use

The pipeline refuses all three by name, with the reason, rather than failing on a missing
file — see `WITHHELD_DECODERS` in `cellgemma_kit/constants.py`. The ten decoders this copy
carries are exactly the ten the run form offers, so the hosted copy and the software agree.

Anyone entitled to the `parse` decoder — for instance under a commercial licence from Parse
Biosciences, or for non-commercial work — can supply their own copy through the pipeline's
`custom_decoder` input, together with the library depth and pseudobulk size it was trained
with. Cirro does not need to distribute it for them to use it.

### Decoders present in this copy

`tahoe`, `emeraldbay`, `sciplex`, `k562`, `hepg2`, `jurkat`, `rpe1`, `norman`, `vcc`, `dong`

## 3. Files are arranged differently from upstream

Upstream keeps twelve files at the repository root and the decoders under
`decoders/<name>/`. This copy splits that root into two directories, so that CPU-only tasks
stage about 150 MB instead of the full 15.6 GB:

```
model/     config.json, generation_config.json, tokenizer.json, tokenizer_config.json,
           model.safetensors.index.json, model-0000{1,2,3}-of-00003.safetensors
assets/    controls_sample.json, kg_sentences.json, tokenizer.json, decoders/<name>/
```

Two consequences worth stating plainly:

- **`tokenizer.json` appears twice.** The copy under `assets/` is identical to the one under
  `model/`; it is there so CPU tasks can count tokens without staging the weights. It is a
  duplicate, not a variant.
- **`.gitattributes` is not carried.** It is Git LFS plumbing with no meaning outside a Git
  repository.

No file content changes as a result of the rearrangement. A recipient who wants the
original layout can reconstruct it by moving the contents of `model/` and `assets/` back to
a single root and dropping the duplicate `tokenizer.json`.

## 4. Files added alongside the model

None of these come from Google. They are Cirro's, added to satisfy Apache-2.0 §4(a) and to
record provenance and attribution:

| File | What it is |
|---|---|
| `LICENSE` | The full Apache License 2.0 text. Required by §4(a), because the upstream repository ships no LICENSE file of its own. |
| `README.md` | Google's model card, reproduced unmodified from the pinned revision. |
| `ATTRIBUTION.md` | Credit for the third-party data behind the weights and helper files, including STRING (CC BY 4.0), Replogle 2022 (CC BY 4.0), EmeraldBay (CC BY 4.0), and Tahoe-100M, Dong and the Virtual Cell Challenge set (CC0 1.0). |
| `SOURCE.txt` | Upstream URL, revision, download date, and the sha256 of each file under `model/` and `assets/` — what was downloaded from Google. The five files listed in this table are not hashed. |
| `MODIFICATIONS.md` | This file. |

## 5. Trademark

CellGemma is a model developed and released by Google DeepMind. "CellGemma" and "Gemma" are
marks of Google LLC, used here only to identify the model this copy contains. This copy is
not a Google product, and Cirro is not affiliated with, endorsed by, or sponsored by Google.

## 6. Getting the complete original

Nothing here replaces the upstream repository. The complete thirteen-decoder release is at
https://huggingface.co/google/cellgemma-e4b, is not gated, and needs no agreement to
download. Anyone who wants the files this copy omits should take them from Google directly
and satisfy themselves about the source-data terms for their own use.

Each omission is explained above, against the licence that caused it. The upstream terms
are the primary source for all of it: the model card, the Apache-2.0 licence, and the
licence of each decoder's training data as its publisher states it.

---

*Maintained with the hosted copy. When the pinned revision changes, or a decoder is added
or removed, update this file in the same change.*
