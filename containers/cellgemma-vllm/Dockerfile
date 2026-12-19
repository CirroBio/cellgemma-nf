# cirrobio/cellgemma-vllm - the GPU image for the GENERATE step.
#
# A derived image is required, not a convenience. The upstream image sets
# ENTRYPOINT ["vllm", "serve"]. Nextflow on AWS Batch supplies a *command*,
# not an entrypoint, so the task script would arrive as arguments to
# `vllm serve` and every task would fail. Resetting ENTRYPOINT is the reason
# this file exists; `procps` is the second reason.
#
# Nothing is added on top of vLLM: the vendored `cellgemma_kit` package ships
# in the pipeline repo and is staged by Nextflow, and no model weights are
# baked in.
#
# Pinned by digest, not by tag alone: a tag can be re-pushed, and
# `provenance.json` records the digest that actually ran. Re-resolve with:
#   docker buildx imagetools inspect vllm/vllm-openai:v0.34.0
# See containers/README.md.
FROM vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1

LABEL org.opencontainers.image.title="cellgemma-vllm" \
      org.opencontainers.image.description="vLLM runtime for the nf-cellgemma GENERATE step" \
      org.opencontainers.image.source="https://github.com/CirroBio/cellgemma-nf" \
      org.opencontainers.image.licenses="Apache-2.0"

# Nextflow's task wrapper polls `ps` to record task resource usage. The
# upstream image does not ship procps.
RUN apt-get update \
 && apt-get install -y --no-install-recommends procps \
 && rm -rf /var/lib/apt/lists/*

# No outbound traffic from a task. Weights, the
# tokenizer and every helper asset are staged from S3 by Nextflow, so there is
# nothing for these libraries to fetch; if one of them tries, it is a staging
# bug and should fail rather than silently download.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

# Both lines matter. ENTRYPOINT [] clears `vllm serve`; CMD is reset so the
# upstream image's serve arguments are not inherited as a default command.
ENTRYPOINT []
CMD ["/bin/bash"]
