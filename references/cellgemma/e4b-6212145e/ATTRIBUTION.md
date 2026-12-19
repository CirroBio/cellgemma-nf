# Attribution for the data behind this copy of CellGemma

This file credits the third-party data that CellGemma was built from. It travels with
Cirro's hosted copy of `google/cellgemma-e4b` at revision
`6212145e0131d3744171739ea5232afc6aaa7c76`.

**What this copy actually contains.** No dataset is reproduced here. Google DeepMind
transformed the datasets below into model weights and helper files: a fine-tuned 8B-parameter
checkpoint, a small MLP decoder per dataset, a per-gene mean-shift vector per dataset, a
sample of control expression profiles, and a file of natural-language sentences describing
gene interactions. Those derived artefacts are what Cirro hosts, under the Apache License
2.0 that Google applied to them (`LICENSE`, alongside this file).

Several of the sources below ask for credit as a condition of their licence. This file is
how that credit is given. Where a source asks for something Cirro cannot supply, that is
stated rather than guessed.

---

## 1. Which file came from which source

| File in this copy | Derived from |
|---|---|
| `model/model-0000{1,2,3}-of-00003.safetensors` | all ten perturbation fine-tuning datasets, the pre-training corpora, and the Gemma 4 E4B backbone (§6) |
| `assets/kg_sentences.json` | STRING (§2.1) |
| `assets/controls_sample.json` | Tahoe-100M (§3.1) and Replogle 2022 (§2.3) |
| `assets/decoders/tahoe/` | Tahoe-100M (§3.1) |
| `assets/decoders/emeraldbay/` | EmeraldBay (§2.2) |
| `assets/decoders/sciplex/` | SciPlex 3 (§4) |
| `assets/decoders/{k562,hepg2,jurkat,rpe1}/` | Nadig & Replogle Perturb-seq (§4) |
| `assets/decoders/norman/` | Norman combinatorial CRISPRa (§4) |
| `assets/decoders/vcc/` | Virtual Cell Challenge 2025 (§3.3) |
| `assets/decoders/dong/` | Dong PBMC (§3.2) |

Each decoder directory holds `model.safetensors`, `config.json` and
`mean_delta_global.json`. The mean-shift file is a per-gene aggregate computed from its
source dataset, so it is the artefact closest to the underlying measurements.

## 2. Sources licensed CC BY 4.0 — attribution required

These three require credit as a condition of reuse. Each entry gives the creator, the work,
where it came from, the licence, and what was changed.

### 2.1 STRING

- **Creators:** Szklarczyk D, Kirsch R, Koutrouli M, Nastou K, Mehryary F, Hachilif R, Gable AL, Fang T, Doncheva NT, Pyysalo S, et al., for the STRING Consortium.
- **Work:** The STRING database — protein–protein association networks and functional enrichment analyses for any sequenced genome of interest. *Nucleic Acids Research* 51(D1):D638–D646, 2023. https://doi.org/10.1093/nar/gkac1000
- **Source:** https://string-db.org
- **Licence:** Creative Commons Attribution 4.0 International. https://creativecommons.org/licenses/by/4.0/
- **Changes made:** Google DeepMind extracted, for each perturbation target gene, its top 20 strongest interacting partners — preferring interactions scored ≥ 0.700 and falling back to ≥ 0.400 for less-studied genes — mapped STRING's protein identifiers onto HGNC gene symbols, and converted the resulting interaction records into natural-language relational sentences. Those sentences are `assets/kg_sentences.json`. The sentences are a transformation of STRING's data, not a copy of it.

**STRING release: not known.** STRING asks that it be credited together with its version,
both in the metadata accompanying derived data and in the documentation of trained models.
Cirro cannot supply the version. Google's technical report cites the 2023 paper and
describes the extraction method in detail, but never names the release it downloaded.
STRING v12.0 was current from 2023-07-26 to 2026-09-29 and v12.5 from 2026-09-29; CellGemma
was built during 2026 and released on 2026-12-01, so either is possible. Guessing would
make the attribution wrong rather than incomplete, so the gap is recorded instead. Cirro has
asked Google to confirm the release; when it answers, replace this paragraph with the
version.

STRING is credited here as a data source. Nothing in this file implies endorsement by the
STRING Consortium.

### 2.2 EmeraldBay

- **Creator:** Tahoe Therapeutics (`tahoebio`).
- **Work:** EmeraldBay — single-cell cancer pharmacology screen of transcriptomic responses to targeted small molecules and combination therapies in cancer cell lines.
- **Source:** https://huggingface.co/datasets/tahoebio/EmeraldBay
- **Licence:** Creative Commons Attribution 4.0 International. https://creativecommons.org/licenses/by/4.0/
- **Changes made:** Google DeepMind pseudobulked the single-cell counts, restricted them to protein-coding genes, library-size normalised and log1p transformed them, and trained the `emeraldbay` ExpressionDecoder and its mean-shift vector on the result. No part of the dataset is reproduced here.

### 2.3 Replogle et al. 2022 genome-scale Perturb-seq

- **Creators:** Replogle JM, Saunders RA, Pogson AN, Hussmann JA, Lenail A, Guna A, Mascibroda L, Wagner EJ, Adelman K, Lithwick-Yanai G, et al.
- **Work:** Mapping information-rich genotype–phenotype landscapes with genome-scale Perturb-seq. *Cell* 185(14):2559–2575, 2022.
- **Source:** processed Perturb-seq datasets, https://doi.org/10.25452/figshare.plus.20029387.v1
- **Licence:** Creative Commons Attribution 4.0 International. https://creativecommons.org/licenses/by/4.0/ (a companion figshare record of commonly requested supplemental files is CC0 1.0)
- **Changes made:** Google DeepMind derived the bundled K562 control expression profiles in `assets/controls_sample.json` from the unperturbed cells of this screen, pseudobulked and normalised as above.

## 3. Sources dedicated to the public domain under CC0 1.0

CC0 waives all rights, so no attribution is owed for these. Credit is given anyway, because
the work deserves it and because a reader tracing provenance should be able to.

### 3.1 Tahoe-100M
Zhang J, Ubas AA, De Borja R, Svensson V, Thomas N, Thakar N, Lai I, Winters A, Khan U, Jones MG, et al. *Tahoe-100M: a giga-scale single-cell perturbation atlas for context-dependent gene function and cellular modeling.* Generated by Tahoe Therapeutics; distributed through the Arc Virtual Cell Atlas.
Source: https://huggingface.co/datasets/tahoebio/Tahoe-100M and https://arcinstitute.org/tools/virtualcellatlas — CC0 1.0.
Behind the `tahoe` decoder and the bundled A549 control profiles.

### 3.2 Dong PBMC cytokine screen
Dong M, Wang B, Wei J, de O. Fonseca AH, Perry CJ, Frey A, Ouerghi F, Foxman EF, Ishizuka JJ, Dhodapkar RM, et al. *Causal identification of single-cell experimental perturbation effects with CINEMA-OT.* *Nature Methods* 20(11):1769–1779, 2023.
Source: Dryad, https://doi.org/10.5061/dryad.4xgxd25g1 — CC0 1.0.
Behind the `dong` decoder, the only PBMC cytokine context in this copy.

### 3.3 Virtual Cell Challenge 2025
Roohani YH, Hua TJ, Tung P-Y, Bounds LR, Yu FB, Dobin A, Teyssier N, Adduri A, Woodrow A, Plosky BS, et al. *Virtual Cell Challenge: toward a Turing test for the virtual cell.* *Cell* 188(13):3370–3374, 2025. H1 human embryonic stem cell perturbation data generated by Arc Institute.
Source: Arc Virtual Cell Atlas, https://arcinstitute.org/tools/virtualcellatlas — CC0 1.0.
Behind the `vcc` decoder.

*Take this data from the Atlas, not from the Challenge portal.* The same H1 dataset is
distributed both ways, and the two are not interchangeable: the Atlas release is CC0, while
the copy at `virtualcellchallenge.org` sits behind a registered account whose Website Terms
of Use restrict reproduction of site content and limit account use to participating in the
Challenge. Google's technical report cites the Atlas, so the CC0 distribution is the one in
this chain. Anyone refreshing this copy should keep it that way.

### 3.4 scBaseCount
Arc Institute's AI-curated single-cell RNA-seq corpus, used in pre-training.
Source: https://arcinstitute.org/tools/virtualcellatlas — CC0 1.0.

*Arc Virtual Cell Atlas is a trademark of Arc Research Institute, named here only to
identify the source.*

## 4. Sources with no licence attached

Four of the ten decoders here derive from data deposited in NCBI GEO, or in GEO and
figshare, with no licence statement of any kind. No reuse terms were granted, and none were
imposed.

| Source | Accession | Behind |
|---|---|---|
| Srivatsan SR, McFaline-Figueroa JL, Ramani V, Saunders L, Cao J, Packer J, Pliner HA, Jackson DL, Daza RM, Christiansen L, et al. *Massively multiplex chemical transcriptomics at single-cell resolution.* *Science* 367(6473):45–51, 2020. (SciPlex 3) | GEO GSE139944 | `sciplex` |
| Norman TM, Horlbeck MA, Replogle JM, Ge AY, Xu A, Jost M, Gilbert LA, Weissman JS. *Exploring genetic interaction manifolds constructed from rich single-cell phenotypes.* *Science* 365(6455):786–793, 2019. | GEO GSE133344 | `norman` |
| Nadig A, Replogle JM, Pogson AN, Murthy M, McCarroll SA, Weissman JS, Robinson EB, O'Connor LJ. *Transcriptome-wide analysis of differential expression in perturbation atlases.* *Nature Genetics* 57(5):1228–1237, 2025. | GEO GSE264667, and figshare | `k562`, `hepg2`, `jurkat`, `rpe1` |

NCBI's policy states that NCBI "places no restrictions on the use or distribution of the
data contained therein", and that it does not accept data where the submitter has requested
restrictions on reuse or redistribution — but also that NCBI holds no rights to transfer,
so it cannot grant permission either. These works are credited here on the ordinary
scholarly basis, not under a licence.

## 5. Datasets behind the weights whose decoders are not in this copy

The checkpoint in `model/` was fine-tuned on ten perturbation datasets. Three of them have
no decoder here, for the reasons set out in `MODIFICATIONS.md` §2 — but the weights were
still trained on them, and an attribution file that listed only the decoders present would
misdescribe what this copy contains.

- **Parse 10M PBMC.** Oesinghaus L, Becker S, Vornholz L, Papalexi E, Pangallo J, Moinfar AA, Liu J, La Fleur A, Shulman M, Marrujo S, et al. *A single-cell cytokine dictionary of human peripheral blood.* bioRxiv, 2025. Parse Biosciences, https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/ — CC BY-NC 4.0.
- **LINCS L1000.** Subramanian A, Narayan R, Corsello SM, Peck DD, Natoli TE, Lu X, Gould J, Davis JF, Tubelli AA, Asiedu JK, et al. *A next generation connectivity map: L1000 platform and the first 1,000,000 profiles.* *Cell* 171(6):1437–1452, 2017. Broad Institute Connectivity Map; GEO GSE92742 and GSE70138.
- **TISCH2.** Han Y, Wang Y, Dong X, Sun D, Liu Z, Yue J, Wang H, Li T, Wang C. *TISCH2: expanded datasets and new tools for single-cell transcriptome analyses of the tumor microenvironment.* *Nucleic Acids Research* 51(D1):D1425–D1431, 2023. Nineteen GEO accessions.

## 6. Pre-training corpora and backbone

The checkpoint was pre-trained on unperturbed single-cell expression and gene text before
any perturbation fine-tuning:

- **CZ CELLxGENE Discover** — Chan Zuckerberg Initiative. https://cellxgene.cziscience.com
- **Human Cell Atlas** — https://www.humancellatlas.org
- **scBaseCount** — Arc Institute, CC0 1.0 (§3.4)
- **WikiCrow** — FutureHouse; literature-derived functional summaries for human protein-coding genes

CellGemma is built on **Gemma 4 E4B** (`google/gemma-4-E4B-it`), released by Google DeepMind
under the Apache License 2.0.

Licence terms for CZ CELLxGENE Discover, the Human Cell Atlas and WikiCrow were not verified
when this file was written. CELLxGENE and the HCA aggregate many contributed datasets whose
terms vary by contributor. These corpora sit behind the weights only; no file in this copy
is derived from them directly.

## 7. Citing this work

Anyone publishing results produced with CellGemma should cite:

> Wang, Mahmoudieh et al. *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma.* Google DeepMind technical report, December 2026. https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf

together with STRING (§2.1) and the source dataset of whichever decoder was used, named in
each run's `provenance.json`.

## 8. How these licences were established

Every licence named above was read from the source's own repository or terms page on
2026-12-08 — the Hugging Face dataset API for Tahoe-100M and EmeraldBay, the Dryad API for
the Dong record, the figshare API for the Replogle records, the Arc Virtual Cell Atlas page
for the CC0 datasets, and the STRING access page. Where this file says a licence could not
be verified, it could not be verified, rather than being assumed.

Each source's terms are linked against its entry above; those are the primary sources.

## 9. Trademark

CellGemma is a model developed and released by Google DeepMind. "CellGemma" and "Gemma" are
marks of Google LLC, used here only to identify the model this copy contains. This copy is
not a Google product, and Cirro is not affiliated with, endorsed by, or sponsored by Google.
Other names above are the marks of their respective owners, named only to identify the
sources credited.

---

*Maintained with the hosted copy. When the pinned revision changes, or a decoder is added or
removed, update this file in the same change.*
