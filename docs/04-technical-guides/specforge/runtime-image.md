# SpecForge ROCm runtime image

Image for [Run SpecForge with Primus](running.md). That page is the `primus-cli`
entrypoint and MI355X results; YAML/env/CLI knobs are in
[configuration](configuration.md). This page is the install reference.

The published `primus` wheel does **not** include `primus/backends/specforge/`.
The [Dockerfile](https://github.com/AMD-AGI/Primus/blob/main/examples/specforge/docker/Dockerfile)
installs **this Primus checkout** editable with `--no-deps`.

## What Primus owns

| Piece | Owner |
| --- | --- |
| ROCm SGLang + PyTorch | Official SGLang image (do not let pip replace it) |
| Draft architecture, data scripts, `specforge train` / `specforge export` | [SpecForge](https://github.com/sgl-project/SpecForge) |
| Capture / train launch, experiment YAML, ROCm stack preflight | Primus `framework: specforge` |

## Conflict policy

| Component | Install method |
| --- | --- |
| SGLang / torch | Keep the base image versions |
| SpecForge | `pip install -e . --no-deps --ignore-requires-python` at a pinned git SHA |
| Capture plugin | `pip install -e plugins/sglang-spec-capture --no-deps` from that same checkout |
| Primus | `pip install -e /opt/primus --no-deps` (this tree, not the PyPI wheel) |
| Extra imports | Allowlist in [`install-light-deps.sh`](https://github.com/AMD-AGI/Primus/blob/main/examples/specforge/docker/install-light-deps.sh), each `--no-deps` |
| tensorboard | Exception. The Dockerfile installs `tensorboard>=2.14,<2.21` with dependencies, constrained to versions already in the base image, so pip cannot upgrade numpy, protobuf, grpcio, setuptools, or pillow. `SummaryWriter` imports tensorboard's own tree, and a `--no-deps` copy leaves `--report-to tensorboard` broken. tensorboard 2.21 requires `protobuf>=6.31.1` and `grpcio>=1.74`; the upper bound keeps that release out so the constraint holds instead of upgrading the SGLang stack. |

Do **not** run `primus-cli deps sync` in this image. That path installs Megatron /
CUDA wheels and will clobber the ROCm stack.

## Build

Build from the **Primus repository root** using the shared helper:

```bash
uv run --no-project python examples/specforge/docker/build.py mi35x --build
uv run --no-project python examples/specforge/docker/build.py mi30x --build
```

[`images.json`](https://github.com/AMD-AGI/Primus/blob/main/examples/specforge/docker/images.json)
is the single source of truth for SGLang's version, ROCm tag, architecture-specific
base digests, and SpecForge's commit pin. Primus's version comes from
its existing `primus/__init__.py`; it is not duplicated in the manifest.

The helper supplies the Dockerfile build arguments in both CI and local builds.
It uses an allowlisted tar context from this repository and requires Docker with
BuildKit. A bare `docker build` no longer supplies the required pins automatically.
To inspect the resolved pins and default local tag without building:

```bash
uv run --no-project python examples/specforge/docker/build.py mi35x
```

The default tag combines Primus and SGLang versions, the first 12 characters of
SpecForge's commit, and the architecture variant:
`v<primus>-sglang<sglang>-specforge-<commit>-mi35x`.
SpecForge is identified by its source commit, not a package release version.
For the convenient local name used in this guide's run examples:

```bash
uv run --no-project python examples/specforge/docker/build.py mi35x --build \
  --tag primus-specforge:local-mi35x
```

The Dockerfile installs the SpecForge SGLang capture plugin. It installs both
source trees with `--no-deps` (SpecForge also uses `--ignore-requires-python`), preserves the base ROCm stack, installs the constrained
tensorboard dependencies, and runs the existing GPU-free smoke checks.
Changing pins still requires rebuilding and validating the resulting runtime.

The image preloads `libgcc_s.so.1` to prevent a Mooncake TCP client abort
during shutdown. It also adjusts two SpecForge kernel options at build time.
For PyTorch before 2.11, it omits the redundant Triton backend selector that
Inductor emits as an undefined constant. For split attention, it uses IEEE
dot precision because ROCm Triton rejects TF32 on MI355X. The build checks
the expected source patterns so upstream changes trigger a review.

The December 15 images use SGLang 1.0.0 on ROCm 7.2.0 for MI30x and MI35x.
The earlier MI35x build with SpecForge `c08d14d3` passed a single-node Qwen3.5-4B DFlash smoke test on two
MI355X GPUs. Fresh offline capture retained all 48 examples, and the online
producer captured 48 prompts without failures. Offline and online training each
saved a step-2 checkpoint with finite draft weights. This check covers neither
convergence nor multi-node operation. The MI30x build remains untested.

Primus online mode enables `SPECFORGE_SPEC_CAPTURE=1` in each capture server and
adds `specforge_spec_capture` to an existing `SGLANG_PLUGINS` allowlist. It sends
`deployment.disaggregated.server_capture=plugin` to the producer and consumers,
which selects the plugin request format. Remove any explicit `server_capture=patch`
or `DISAGG_SERVER_CAPTURE=patch` setting before migrating. Primus owns the capture
flags; remove legacy capture flags from `sglang_extra_args`.

Preflight checks plugin capabilities and requires the SGLang version prefix
1.0.0 by default. PRIMUS_SPECFORGE_PIN_SGLANG can override that prefix.
An empty value disables only the version check. Offline training from existing
shards needs no capture plugin.

## Offline capture

Primus starts a loopback Mooncake master and plugin-enabled SGLang server
for each local TP group. One CPU worker per group runs SpecForge's native
prepare_hidden_states.py with the server URL and Mooncake environment.
The server owns TP, so tp_size must divide nproc_per_node on each node.
Primus closes both services on exit. A custom specforge_capture.script
continues to bypass the launcher.

Use the canonical draft YAML preset in the capture and training recipes.
Replace legacy strategy and draft_model_config capture fields with draft.
Convert older training weights with SpecForge's scripts/convert_legacy_checkpoint.py
before importing them through initialization.checkpoint.

## CI image publication

The `Build SpecForge Images` workflow builds two separate images in
`docker.io/tasimage/primus-specforge`, following SGLang's architecture variants:

- `mi30x`: gfx942, using the corresponding pinned SGLang base image.
- `mi35x`: gfx950, using the corresponding pinned SGLang base image.

Both base digests are recorded in `examples/specforge/docker/images.json`.
The matrix uses the same Dockerfile and SpecForge source pin for both variants.
It streams the required files from the Primus checkout as the build context and
requires a Linux Docker runner with BuildKit enabled. No GPU is needed to build.

Build frequency:

- Non-draft PRs build only for changes under `examples/specforge/` (including
  Docker files and training recipes), `primus/backends/specforge/`, the image-build
  workflow, or its `.github/scripts/specforge_image_changes.py` helper.
  Draft PRs wait until marked ready for review.
- Main is checked nightly at **06:23 UTC**. Both variants build only when tracked
  image inputs differ from the last successful main publication of both variants.
  Ordinary pushes to main do not trigger image builds.
- Version-tag pushes (`v*`) and manual dispatches always build, even if inputs
  are unchanged. Use manual dispatch when an immediate main image is needed.

The nightly check covers the allowlisted build context (`primus/`, `runner/`,
`examples/specforge/`, `primus_cli.py`, `pyproject.toml`, `LICENSE`, `README.md`)
and `.gitattributes`, plus the workflow/change-check helper. It compares Git trees,
so unrelated changes
and fully reverted changes do not rebuild images. PR builds, skipped nights,
failed runs, and partial/skipped publications cannot advance the reference.
With no retained successful main publication, the first nightly bootstraps both
variants. An unavailable published commit also triggers a recovery build, so a
main history rewrite cannot leave every nightly failing on a missing object.
Other Git comparison or GitHub API failures fail the check rather than silently
skipping a build. Main publications are serialized; a nightly cannot cancel an
active manual rebuild. Only PR runs cancel older in-progress runs.
Mutable upstream dependencies changing without a
tracked input change require a manual build or a pin update.

The `ci:gpu` label does not gate image builds. The build runs the Dockerfile's
existing GPU-free checks; the nightly decision runs on a lightweight hosted
runner before allocating the Docker build runner.

The main CPU CI runs the gate tests even for PRs outside the image path filters.
Shared core/CLI changes intentionally wait for nightly image coverage unless a
maintainer requests a manual image build. Reference lookup scans retained successful
runs, including skipped nights, to find actual publication; this costs one job-list
request per candidate run rather than maintaining separate writable checkpoint state.

Main and version-tag builds publish the version-bearing tag described above.
PR builds publish `pr-<number>-<version-bearing-tag>` so they cannot overwrite
main/release tags. Manual branch runs outside `main` prepend
`sha-<Primus-commit-prefix>-` to avoid overwriting main/release tags.
No CI run IDs or attempt numbers are included in image tags.
There is no architecture-neutral `latest` tag. Tags can move on rebuild;
use a registry digest to identify exact image contents.

The `specforge-image-mi30x` and `specforge-image-mi35x` workflow artifacts record
the base image, Primus revision, local image ID, and published registry digest.
Use the published `repository@sha256:...` reference for reproducible downstream
jobs; convenience tags can move on a later run. These artifacts describe image
builds, not GPU validation of either architecture.

Maintainers must provision `tasimage/primus-specforge` and grant the existing
`PRIMUS_DOCKER_HUB_TOKEN` permission to push and, for private images, pull it.
Trusted runs fail publication if that secret is missing. Fork and Dependabot
PRs build without publishing or receiving registry credentials. Registry login
uses a temporary Docker configuration removed when the publish step exits.

## Run

```bash
docker run -it --name primus-specforge \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  --ipc=host --shm-size=64g --network host \
  -e HF_HOME=/data/hf-cache \
  -e HF_TOKEN \
  -v /path/to/data:/data \
  primus-specforge:local-mi35x \
  bash
```

`--device=/dev/kfd --device=/dev/dri --group-add video` are required for ROCm.
`--ipc=host --shm-size=64g` is enough shared memory for multi-GPU capture/train.
Re-enter with `docker exec -it primus-specforge bash`.

From the host, `primus-cli container` is the same as `docker run` plus
`primus-cli direct` inside. ROCm devices are mapped by default; set
`--shm-size 64g` and this image (not the default `rocm/primus` tag):

```bash
./runner/primus-cli container --image primus-specforge:local-mi35x \
  --shm-size 64g --volume /path/to/data:/data \
  -- train pretrain \
  --config examples/specforge/configs/qwen3.5-4b-dflash-offline.yaml
```

Inside the image:

- Primus: `/opt/primus` (`WORKDIR`)
- SpecForge: `/workspace/SpecForge` (`SPECFORGE_ROOT`)
- Capture plugin is installed in the SGLang environment

Set `HF_TOKEN` if the target model is gated. Point `HF_HOME` at a durable cache
so model weights are not re-downloaded.

Launch capture or train with `primus-cli` from `/opt/primus`. See
[Run SpecForge with Primus](running.md).

Capture and online SGLang on this image use AITER with the radix cache off.
Primus sets that at launch; you do not put it in YAML or export it.
