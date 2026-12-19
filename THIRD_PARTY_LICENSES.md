# Third-party licenses

`nf-cellgemma` itself is Apache-2.0 (see `LICENSE`). It does not vendor the
source of any package listed here: these are installed into the two container
images (`containers/cellgemma-vllm`, `containers/cellgemma-tools`) from their
published distributions, and each carries its own license inside the image.
This file records what those licenses are.

Code vendored into this repository is covered separately by `NOTICE`. The
CellGemma model weights and helper assets are not distributed here at all;
they are staged at run time from a hosted copy that carries its own `LICENSE`
and `ATTRIBUTION.md`.

Every entry below was checked against the project's own license file or its
published package metadata on the date in the "verified" column, not asserted
from memory.

## GPU image (`cellgemma-vllm`)

| Package | License | Verified from | Verified |
|---|---|---|---|
| [vLLM](https://docs.vllm.ai/en/latest/) | Apache-2.0 | https://github.com/vllm-project/vllm/blob/main/LICENSE | 2026-12-06 |
| [transformers](https://github.com/huggingface/transformers) | Apache-2.0 | https://github.com/huggingface/transformers/blob/main/LICENSE | 2026-12-06 |
| [tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | https://github.com/huggingface/tokenizers/blob/main/LICENSE | 2026-12-06 |
| [PyTorch](https://pytorch.org) | BSD-3-Clause (note 1) | https://github.com/pytorch/pytorch/blob/main/LICENSE | 2026-12-06 |
| [NumPy](https://numpy.org) | BSD-3-Clause (note 2) | https://github.com/numpy/numpy/blob/main/LICENSE.txt | 2026-12-06 |
| [safetensors](https://github.com/safetensors/safetensors) | Apache-2.0 | https://github.com/safetensors/safetensors/blob/main/LICENSE | 2026-12-06 |

The upstream `vllm/vllm-openai` base image contains a great deal more than
this — a CUDA runtime, the NVIDIA libraries and vLLM's full dependency tree.
Those carry their own terms, including NVIDIA's; the table above covers only
the packages this pipeline calls directly.

## CPU image (`cellgemma-tools`)

| Package | License | Verified from | Verified |
|---|---|---|---|
| [NumPy](https://numpy.org) | BSD-3-Clause (note 2) | https://github.com/numpy/numpy/blob/main/LICENSE.txt | 2026-12-06 |
| [SciPy](https://scipy.org/) | BSD-3-Clause | https://github.com/scipy/scipy/blob/main/LICENSE.txt | 2026-12-06 |
| [pandas](https://pandas.pydata.org) | BSD-3-Clause | https://github.com/pandas-dev/pandas/blob/main/LICENSE | 2026-12-06 |
| [anndata](https://anndata.scverse.org/) | BSD-3-Clause | https://github.com/scverse/anndata/blob/main/LICENSE | 2026-12-06 |
| [h5py](https://www.h5py.org/) | BSD-3-Clause | https://github.com/h5py/h5py/blob/master/LICENSE | 2026-12-06 |
| [scikit-learn](https://scikit-learn.org) | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn/blob/main/COPYING | 2026-12-06 |
| [matplotlib](https://matplotlib.org) | matplotlib License, PSF-based (note 3) | https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE | 2026-12-06 |
| [pyarrow](https://arrow.apache.org/) | Apache-2.0 | https://github.com/apache/arrow/blob/main/LICENSE.txt | 2026-12-06 |
| [safetensors](https://github.com/safetensors/safetensors) | Apache-2.0 | https://github.com/safetensors/safetensors/blob/main/LICENSE | 2026-12-06 |
| [tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | https://github.com/huggingface/tokenizers/blob/main/LICENSE | 2026-12-06 |
| [RDKit](https://www.rdkit.org/) | BSD-3-Clause (note 4) | https://github.com/rdkit/rdkit/blob/master/license.txt | 2026-12-06 |
| [jinja2](https://jinja.palletsprojects.com/) | BSD-3-Clause | https://github.com/pallets/jinja/blob/main/LICENSE.txt | 2026-12-06 |
| [PyTorch](https://pytorch.org) | BSD-3-Clause (note 1) | https://github.com/pytorch/pytorch/blob/main/LICENSE | 2026-12-06 |
| [POT](https://github.com/PythonOT/POT) | MIT | https://github.com/PythonOT/POT/blob/master/LICENSE | 2026-12-06 |

`PyTorch` and `POT` are used only by the decoder-training step: PyTorch to
build and train the replacement expression decoder, POT for the
optimal-transport pairing of perturbed and control pseudobulks. PyTorch is
installed here from the CPU wheel index
(`https://download.pytorch.org/whl/cpu`), so this image carries no CUDA
runtime; the GPU image's PyTorch is a different, CUDA-enabled build.

## Notes

1. **PyTorch.** The repository `LICENSE` opens with a long block of
   per-contributor copyright attributions, which defeats automatic license
   detection (GitHub reports "Other"), but the operative terms read as
   standard BSD-3-Clause. The published wheel declares a compound expression
   (`Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND
   BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib`) because it bundles
   third-party code such as cutlass, fbgemm and cpuinfo. The compound
   expression is the accurate one for what either image redistributes. The
   two images carry different PyTorch builds — CUDA-enabled in the GPU image,
   the CPU wheel in the tools image — so their bundled-component lists differ
   and should be read off the build that is actually installed.

2. **NumPy.** The project is BSD-3-Clause, but the published wheel declares
   `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` because it vendors
   libdivide, highway, pocketfft, LAPACK-lite and the PCG/Philox/SFC64
   random-number generators. Same caveat as PyTorch: the compound expression
   describes the wheel in the image.

3. **matplotlib.** This is not a standard SPDX license. It is a
   PSF-2.0-derived agreement with matplotlib-specific terms — in particular,
   clause 3 requires a derivative work to carry a brief summary of the
   changes made to matplotlib. This pipeline uses matplotlib unmodified, so
   that clause is not triggered, but do not relabel the license as `PSF-2.0`
   or `BSD-3-Clause` in any downstream manifest. The `LICENSE/` directory of
   the project holds 13 further licenses covering bundled fonts and vendored
   code (FreeType, STIX, BaKoMa, ColorBrewer, HarfBuzz, SheenBidi and
   others).

4. **RDKit.** The upstream RDKit project is BSD-3-Clause. The `rdkit` wheels
   on PyPI, which is what the CPU image installs, are built and published by
   a separate packaging project (`kuelumbus/rdkit-pypi`), not by the RDKit
   project. That project also declares BSD-3-Clause, so the terms are the
   same, but the provenance differs from the rest of this list.

5. **pandas** bundles about 19 third-party license files (PSF, dateutil,
   ultrajson, xsimd, musl, klib and others) although its own declared license
   is a clean BSD-3-Clause.

## Keeping this file correct

Re-check this file whenever a container pin changes:

- a change to the vLLM base tag or digest in
  `containers/cellgemma-vllm/Dockerfile`, which moves transformers,
  tokenizers, PyTorch and NumPy with it;
- any change to the pinned versions in
  `containers/cellgemma-tools/Dockerfile`;
- any package added to either image.

Verify each entry from the project's own license file or its published
package metadata. Do not carry an entry forward on the assumption that a
license did not change.
