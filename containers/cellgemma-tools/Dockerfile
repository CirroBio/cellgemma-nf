# cirrobio/cellgemma-tools - the CPU image for every non-GPU step:
# VALIDATE_PERTURBATIONS, BUILD_PROFILES, LOAD_CONTROLS, BUILD_PROMPTS,
# DECODE_SCORE, AGGREGATE, EXPLORER, EVALUATE and TRAIN_DECODER.
#
# Python 3.12 matches the GPU image, so the vendored `cellgemma_kit` package
# runs on the same interpreter in both. The package itself is not installed
# here: it ships in the pipeline repo and is staged by Nextflow, so it
# versions with the pipeline rather than with the image.
#
# scanpy is deliberately absent. 10x `.h5` files are read with h5py directly.
FROM python:3.12-slim

LABEL org.opencontainers.image.title="cellgemma-tools" \
      org.opencontainers.image.description="CPU toolchain for the nf-cellgemma pipeline" \
      org.opencontainers.image.source="https://github.com/CirroBio/cellgemma-nf" \
      org.opencontainers.image.licenses="Apache-2.0"

# Nextflow's task wrapper polls `ps` to record task resource usage, and
# python:3.12-slim does not ship procps.
RUN apt-get update \
 && apt-get install -y --no-install-recommends procps \
 && rm -rf /var/lib/apt/lists/*

# Every version is pinned so a rebuild of this Dockerfile produces the same
# toolchain. `--only-binary=:all:` makes a missing wheel a build failure
# rather than a source build in an image with no compiler.
#
# tokenizers MUST match the version vLLM v0.34.0 resolves in the GPU image.
# CPU-side token counts are what BUILD_PROMPTS uses to set `max_model_len`
# and to assert the 4,128-token reference prompt (acceptance test 1); a
# different tokenizer build on the two sides would make those counts
# disagree with what the GPU actually sees. Confirm after any change to the
# GPU base image:
#   docker run --rm --entrypoint pip cirrobio/cellgemma-vllm:<tag> show tokenizers
#
# anndata is held at 0.13.5: 0.14 and later require Python 3.13.
RUN pip install --no-cache-dir --only-binary=:all: \
      numpy==2.5.5 \
      scipy==1.18.1 \
      pandas==3.1.2 \
      pyarrow==26.0.1 \
      anndata==0.13.5 \
      h5py==3.16.0 \
      safetensors==0.8.0 \
      tokenizers==0.23.3 \
      rdkit==2026.9.3 \
      scikit-learn==1.9.1 \
      matplotlib==3.11.2 \
      jinja2==3.1.6 \
      POT==0.9.7.post1 \
      pytest==9.2.0

# PyTorch, CPU build only, kept in its own RUN against the CPU wheel index.
# TRAIN_DECODER needs it: that step builds and trains the replacement
# ExpressionDecoder (13-dim input, BatchNorm1d, three 32-unit ReLU layers,
# Adam, asymmetric MSE). The backbone never runs during decoder training, so
# there is no GPU work in this image and no reason to carry CUDA — the
# default PyPI wheel for linux/amd64 bundles the CUDA runtime and is several
# GB. Do not fold this into the list above: without `--index-url` pip would
# resolve the CUDA wheel.
RUN pip install --no-cache-dir --only-binary=:all: \
      --index-url https://download.pytorch.org/whl/cpu \
      torch==2.15.0

# No display in a Batch task; figures are written to file.
ENV MPLBACKEND=Agg

# No outbound traffic from a task. The two vLLM and
# transformers variables are set in the GPU image, where those libraries run.
ENV HF_HUB_OFFLINE=1 \
    DO_NOT_TRACK=1

CMD ["/bin/bash"]
