# Container images

Two images, both published to the Cirro public ECR registry,
`public.ecr.aws/cirrobio`. Neither contains model weights, and neither
contains the vendored `cellgemma_kit` package — that ships in the pipeline
repo under `bin/cellgemma_kit/` and is staged by Nextflow, so it
versions with the pipeline rather than with an image.

| Image | Built from | Used by |
|---|---|---|
| `public.ecr.aws/cirrobio/cellgemma-vllm` | `cellgemma-vllm/Dockerfile`, on `vllm/vllm-openai:v0.34.0` | `GENERATE` (GPU) |
| `public.ecr.aws/cirrobio/cellgemma-tools` | `cellgemma-tools/Dockerfile`, on `python:3.12-slim` | every CPU step |

The GPU image exists for two reasons, both of which break Nextflow on AWS
Batch if they are undone:

- The upstream image sets `ENTRYPOINT ["vllm", "serve"]`. Batch supplies a
  command, not an entrypoint, so the task script would be passed as arguments
  to `vllm serve`. The derived image resets `ENTRYPOINT []`.
- Nextflow's task wrapper polls `ps`, and the upstream image has no `procps`.

## Before you build

- Docker with `buildx`.
- **Build for `linux/amd64`.** Batch GPU nodes are x86-64. On an Apple
  silicon Mac, `--platform linux/amd64` is required; emulated builds of the
  CPU image are slow but work, and the GPU image is a `FROM` plus two layers,
  so it costs little.
- Credentials for the AWS account that owns `public.ecr.aws/cirrobio`. ECR
  Public lives in `us-east-1` only, whatever region you otherwise work in.
- Disk: the GPU image is about 10 GB compressed, more unpacked.

## 1. The vLLM base digest

`cellgemma-vllm/Dockerfile` pins `vllm/vllm-openai:v0.34.0` by digest, so it
builds as committed. Pinning by digest rather than by tag alone matters
because a tag can be re-pushed, and a silent base change would move
transformers, tokenizers and PyTorch underneath the pipeline.

To move to a different base, resolve the new digest and commit it:

```bash
docker buildx imagetools inspect vllm/vllm-openai:v0.34.0 --format '{{.Manifest.Digest}}'
```

Before pinning a *different* base tag, check that the Batch GPU
AMI's NVIDIA driver supports the CUDA version the image is built on
(v0.34.0 is CUDA 13.0.3, which needs driver >= 580).

## 2. Build

Run from the repository root.

```bash
docker buildx build --platform linux/amd64 \
  -t public.ecr.aws/cirrobio/cellgemma-vllm:v0.34.0-1 \
  -f containers/cellgemma-vllm/Dockerfile \
  --load containers/cellgemma-vllm
```

```bash
docker buildx build --platform linux/amd64 \
  -t public.ecr.aws/cirrobio/cellgemma-tools:1.0.0 \
  -f containers/cellgemma-tools/Dockerfile \
  --load containers/cellgemma-tools
```

Tagging convention:

- `cellgemma-vllm:<vllm-version>-<build>` — the base vLLM version plus a
  build number, so a Dockerfile fix on the same base is `v0.34.0-2`.
- `cellgemma-tools:<semver>` — bumped whenever a pinned package version
  changes.

Never reuse a tag for different content. ECR Public tags are mutable, so a
re-push silently replaces what a tag points at; the config pins digests, but
a reused tag makes the build history unreadable.

## 3. Check the two things the GPU image is for

```bash
docker inspect --format '{{json .Config.Entrypoint}}' public.ecr.aws/cirrobio/cellgemma-vllm:v0.34.0-1
```

That must print `null` or `[]`, not `["vllm","serve"]`. And `ps` must exist:

```bash
docker run --rm public.ecr.aws/cirrobio/cellgemma-vllm:v0.34.0-1 ps --version
```

For the CPU image, confirm the toolkit imports and that the tokenizer build
matches the GPU image (see step 6):

```bash
docker run --rm -v "$PWD/bin:/kit" -e PYTHONPATH=/kit public.ecr.aws/cirrobio/cellgemma-tools:1.0.0 python -c "import cellgemma_kit; print(cellgemma_kit.__version__)"
```

## 4. Push

The repositories have to exist before the first push. Creating one that is
already there fails with `RepositoryAlreadyExistsException`, which is
harmless.

```bash
aws ecr-public create-repository --region us-east-1 --repository-name cellgemma-vllm
```

```bash
aws ecr-public create-repository --region us-east-1 --repository-name cellgemma-tools
```

Authenticate Docker to the registry. The token lasts 12 hours.

```bash
aws ecr-public get-login-password --region us-east-1 | docker login --username AWS --password-stdin public.ecr.aws
```

Then push:

```bash
docker push public.ecr.aws/cirrobio/cellgemma-vllm:v0.34.0-1
```

```bash
docker push public.ecr.aws/cirrobio/cellgemma-tools:1.0.0
```

## 5. Get the digest to pin in the Nextflow config

The digest exists only once the image is in a registry — a locally built
image has no pushed digest, and the ECR copy's digest is its own, not the one
the local build reports. After pushing:

```bash
docker buildx imagetools inspect public.ecr.aws/cirrobio/cellgemma-vllm:v0.34.0-1 --format '{{.Manifest.Digest}}'
```

```bash
docker buildx imagetools inspect public.ecr.aws/cirrobio/cellgemma-tools:1.0.0 --format '{{.Manifest.Digest}}'
```

Put the digests in `nextflow.config` **with no tag beside them**:

```groovy
container_tools = 'public.ecr.aws/cirrobio/cellgemma-tools@sha256:...'
container_vllm  = 'public.ecr.aws/cirrobio/cellgemma-vllm@sha256:...'
```

Docker accepts `IMAGE:TAG@sha256:DIGEST`, and Nextflow does not. Its
`ContainerNameValidator` matches `IMAGE` followed by *either* `:TAG` *or*
`@sha256:DIGEST` — alternatives, not both — and the AWS Batch executor checks
the name while building the job definition, so a tag-and-digest reference
fails before any task runs:

```
ERROR ~ Error executing process > 'MODE_PROFILES:BUILD_PROFILES'
Caused by:
  Invalid container image name: public.ecr.aws/cirrobio/cellgemma-tools:1.0.0@sha256:7b6ce38e...
```

Record the tag a digest corresponds to in the comment above those lines
rather than in the reference itself.

Digests, not tags, are what make a run reproducible, and they are what
`provenance.json` records for every run.

Because both images are already in ECR, the HealthOmics execution mode needs
no separate mirror; HealthOmics cannot pull from Docker Hub, but it can pull
from `public.ecr.aws`.

## 6. Keep the two images in step

`tokenizers` must be the same version in both. `BUILD_PROMPTS` runs on CPU and
its token counts set `max_model_len` for the GPU task and back the 4,128-token
reference assertion (acceptance test 1); if the two sides tokenize differently
those counts are wrong about the task that actually runs. After changing the
GPU base image, read the version it resolves and pin the CPU image to match:

```bash
docker run --rm --entrypoint pip public.ecr.aws/cirrobio/cellgemma-vllm:v0.34.0-1 show tokenizers
```

Also after any pin change, re-verify `THIRD_PARTY_LICENSES.md` at the
repository root against the new versions.
