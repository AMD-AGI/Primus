###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Read a training image and write a committed JSON snapshot of its software
stack, so the release notes are rendered from machine-extracted facts instead of
hand-transcribed ones.

The docs are written before the images are published, from the CI images that
passed QA: `--image` is the CI tag that is probed and `--publish-as` the tag the
release will carry, which is the name the snapshot (and the release notes) use.
A retag keeps the image ID, the build date and the size, so the snapshot of the
CI image is the snapshot of the published one. `--expect-digest` refuses a
local tag that has moved to another build.

Everything comes out of one `docker run`: the artifacts the image ships under
/workspace/.manifest/ (full `pip list`, `dpkg -l`, baked env, build tag, and the
Dockerfile it was built from), the native library versions that are not pip
packages (hipBLASLt, RCCL, read from ROCm headers), and the git HEAD of every
checkout under /workspace/ -- which is where the per-family build commit comes
from when the Dockerfile pins PRIMUS_BRANCH=main rather than a commit (the
ARG is PRIMUS_COMMIT from v26.10).

Also verifies the in-repo release Dockerfile against the image's baked-in copy.
The release notes claim v26.4-v26.6 were "cross-checked against the release
Dockerfiles" by hand; this makes that automatic and catches a committed
Dockerfile that is not what the image was actually built from.

`--write-dockerfile` saves the image's baked-in Dockerfile as the release
Dockerfile (.github/workflows/docker-release/Dockerfile.<family>-<version>), so
the file is committed from what the image was built from rather than copied by
hand. An existing file that differs is never overwritten: that is the blocker
the comparison exists to catch.

Usage:
    python tools/release_docs/probe_image.py --version v26.7 --family jax
    python tools/release_docs/probe_image.py --image rocm/primus:v26.7
    python tools/release_docs/probe_image.py --version v26.9 \
        --image registry/ci:primus_ci_8c8b5b3_20261030 --publish-as rocm/primus:v26.9 \
        --expect-digest sha256:cd67... --write-dockerfile
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C  # noqa: E402

# One shell script, one container start. Sections are delimited so a single
# stdout capture yields every artifact.
DELIM = "@@@RELEASE_DOCS_SECTION:"

PROBE_SCRIPT = r"""
set -u
emit() { printf '%s%s@@@\n' "@@@RELEASE_DOCS_SECTION:" "$1"; }

emit requirements
cat /workspace/.manifest/requirements.txt 2>/dev/null

emit pip_live
pip list 2>/dev/null

emit dpkg
cat /workspace/.manifest/dpkg-list.txt 2>/dev/null

emit env
cat /workspace/.manifest/env.txt 2>/dev/null

emit manifest_version
cat /workspace/.manifest/training_docker_version 2>/dev/null

emit dockerfile_name
for candidate in Dockerfile docker-build-recipe.txt; do
    if [ -f "/workspace/.manifest/$candidate" ]; then echo "$candidate"; break; fi
done

emit dockerfile
for candidate in Dockerfile docker-build-recipe.txt; do
    if [ -f "/workspace/.manifest/$candidate" ]; then cat "/workspace/.manifest/$candidate"; break; fi
done

emit python
python --version 2>&1 || true

# The library's own header under ROCm's include/<lib>/; a search only when that is missing. `find` order
# depends on the storage driver, and the ROCm SDK also ships rocprofiler-sdk/rccl.h, which has no version:
# under rootless podman the search found that one first (v26.10 jax: RCCL UNRESOLVED).
version_header() {  # <lib dir> <file> <grep pattern>
    for h in "${ROCM_PATH:-/opt/rocm}/include/$1/$2" "/opt/rocm/include/$1/$2"; do
        [ -f "$h" ] && { echo "$h"; return; }
    done
    find ${ROCM_PATH:-/opt/rocm} /opt/rocm /opt/venv -name "$2" -not -path '*rocprofiler*' 2>/dev/null \
        | while read -r h; do grep -qE "$3" "$h" 2>/dev/null && { echo "$h"; break; }; done
}

emit hipblaslt
header="$(version_header hipblaslt hipblaslt-version.h 'HIPBLASLT_VERSION_MAJOR')"
[ -n "$header" ] && grep -hE 'HIPBLASLT_VERSION_(MAJOR|MINOR|PATCH|TWEAK)' "$header" 2>/dev/null

emit rccl
header="$(version_header rccl rccl.h 'define NCCL_MAJOR')"
[ -n "$header" ] && grep -hE 'define NCCL_(MAJOR|MINOR|PATCH)' "$header" 2>/dev/null

emit workspace_repos
for dir in /workspace/*/; do
    if [ -d "$dir/.git" ]; then
        name="$(basename "$dir")"
        rev="$(git -C "$dir" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "$name $rev"
    fi
done

emit rocm_path
echo "${ROCM_PATH:-}"
"""


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kwargs)


def split_sections(stdout):
    """Split the delimited probe output into {section_name: body}."""
    sections = {}
    current = None
    lines = []
    for line in stdout.splitlines():
        match = re.match(rf"^{re.escape(DELIM)}(\w+)@@@$", line)
        if match:
            if current is not None:
                sections[current] = "\n".join(lines).strip("\n")
            current = match.group(1)
            lines = []
        elif current is not None:
            lines.append(line)
    if current is not None:
        sections[current] = "\n".join(lines).strip("\n")
    return sections


def inspect_image(image):
    """Short image id, build date, sizes, repo digests and the docker image store,
    as the release-notes tables show them.

    The size the release notes quote is the on-disk usage, from `docker images`
    (54.0 GB for rocm/primus:v26.6), not `docker image inspect`, which on the
    containerd image store gives the content (compressed) size (14.3 GB). Both
    depend on how the host's docker stores images, so the probe records which
    store it ran on and only trusts the containerd image store: on a classic
    graphdriver store (e.g. overlay2) `docker images` reported 36.2 GB for
    rocm/jax-training:maxtext-v26.11 where a containerd host reports 53.0 GB, and
    the image ID is the config digest instead of the manifest digest the image is
    pulled by. There the on-disk size is not recorded (as under podman) and the
    image ID is taken from the repo digest. The compressed size comes from the
    registry (`docker manifest inspect`), which is the same on every host.
    The row is matched by image ID rather than by name, so a digest reference or
    a CI tag finds it too.
    """
    result = run(["docker", "image", "inspect", image, "--format", "{{json .}}"])
    if result.returncode != 0:
        raise SystemExit(f"ERROR: docker image inspect {image} failed:\n{result.stderr.strip()}")
    data = json.loads(result.stdout)
    full_id = data.get("Id", "")
    hex_id = full_id.split(":", 1)[-1]  # docker: sha256:<hex>; podman: <hex>
    image_id = hex_id[:12]
    created = (data.get("Created") or "")[:10]
    content_size = data.get("Size") or 0
    digests = sorted(data.get("RepoDigests") or [])
    compressed = registry_compressed_size(image)
    info = {
        "image_id": image_id,
        "created": created,
        "content_size": content_size,
        "size_display": None,
        "digests": digests,
        "compressed_size": compressed,
        "store": None,
    }

    if is_podman():
        # podman counts the image's storage differently (v26.10 jax: 39.4 GB vs docker's 56.2 GB), so its
        # number is not comparable with the published tables: no size; probe on a docker host for it.
        print(
            "WARNING: docker is podman here: the image size is not recorded (probe on a docker host)",
            file=sys.stderr,
        )
        info["store"] = "podman"
        return info
    info["store"] = store = docker_store()
    if store != "containerd":
        print(
            f"WARNING: docker's image store here is {store}, not the containerd image store: the on-disk "
            "size is not recorded (it is not comparable with the release tables: rocm/jax-training:maxtext-v26.11 "
            "showed 36.2 GB on a graphdriver host, 53.0 GB on a containerd host). Probe on a docker host with the "
            "containerd image store for it.",
            file=sys.stderr,
        )
        manifest_id = manifest_digest(image, digests)
        if manifest_id:
            info["image_id"] = manifest_id[:12]
        else:
            # The local ID may be the config digest, not the digest the image is pulled by: record none.
            print(
                f"WARNING: no repo digest of {image} gives its manifest digest ({', '.join(digests) or 'none'}): "
                "the image ID is not recorded",
                file=sys.stderr,
            )
            info["image_id"] = None
        info["content_size"] = compressed  # inspect's Size is not the compressed size here; None if unknown
        return info
    if compressed and abs(content_size - compressed) > 0.01 * compressed:
        print(
            f"WARNING: docker image inspect reports {content_size} bytes, the registry {compressed} (compressed): "
            "check the host's image store before trusting the size",
            file=sys.stderr,
        )
    disk = run(["docker", "images", "--no-trunc", "--format", "{{.ID}} {{.Size}}"])
    for line in disk.stdout.splitlines():
        fields = line.split(None, 1)
        if len(fields) != 2 or fields[0].split(":", 1)[-1] != hex_id:
            continue
        match = re.match(r"([\d.]+)\s*([KMGT]?B)", fields[1].strip())
        if match:
            value, unit = float(match.group(1)), match.group(2)
            info["size_display"] = f"{value:.1f} {unit}"
        break
    return info


def docker_store():
    """'containerd' when docker keeps images in the containerd image store (the
    snapshotter), 'graphdriver:<driver>' (e.g. graphdriver:overlay2) for a classic
    store, 'unknown' when `docker info` fails."""
    out = run(["docker", "info", "--format", "{{.Driver}}|{{json .DriverStatus}}"])
    if out.returncode != 0 or "|" not in out.stdout:
        print(f"WARNING: `docker info` failed: {(out.stderr or out.stdout).strip()}", file=sys.stderr)
        return "unknown"
    driver, _, status = out.stdout.strip().partition("|")
    if "io.containerd.snapshotter" in status:
        return "containerd"
    return f"graphdriver:{driver or 'unknown'}"


def registry_compressed_size(image, arch="amd64"):
    """The image's compressed size, the sum of its layer sizes in the registry
    (`docker manifest inspect -v`, the linux/<arch> manifest of a list); None when
    the registry cannot be read (no login, offline)."""
    out = run(["docker", "manifest", "inspect", "-v", image])
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        data = json.loads(out.stdout)
    except json.JSONDecodeError:
        return None
    for entry in data if isinstance(data, list) else [data]:
        platform = (entry.get("Descriptor") or {}).get("platform") or {}
        if platform and platform.get("architecture") not in (arch, None):
            continue
        manifest = entry.get("OCIManifest") or entry.get("SchemaV2Manifest") or {}
        layers = manifest.get("layers") or []
        if layers:
            return sum(layer.get("size", 0) for layer in layers)
    return None


def manifest_digest(image, digests):
    """The manifest digest the image is pulled by (its repo digest for the probed
    repository, else the only one), or None."""
    name = image.split("@", 1)[0]
    repo = (
        name.rsplit(":", 1)[0] if ":" in name.rsplit("/", 1)[-1] else name
    )  # drop a tag, not a registry port
    mine = [d for d in digests if d.split("@", 1)[0] == repo]
    pick = mine or (digests if len(digests) == 1 else [])
    return digest_of(pick[0]).split(":", 1)[-1] if pick else None


def is_podman():
    """`docker` is podman (e.g. rootless podman behind a docker shim)."""
    out = run(["docker", "--version"])
    return "podman" in (out.stdout + out.stderr).lower()


def digest_of(reference):
    """'repo@sha256:abc' or 'sha256:abc' -> 'sha256:abc'."""
    return reference.rsplit("@", 1)[-1].strip()


def probe_container(image):
    result = run(["docker", "run", "--rm", "--entrypoint", "bash", image, "-c", PROBE_SCRIPT])
    if result.returncode != 0 and not result.stdout.strip():
        raise SystemExit(f"ERROR: probe container failed for {image}:\n{result.stderr.strip()}")
    return split_sections(result.stdout)


def hipblaslt_version(section):
    """1.4.1-8d1ae90e -- MAJOR.MINOR.PATCH with the TWEAK hash appended."""
    macros = C.parse_version_header(
        section,
        [
            "HIPBLASLT_VERSION_MAJOR",
            "HIPBLASLT_VERSION_MINOR",
            "HIPBLASLT_VERSION_PATCH",
            "HIPBLASLT_VERSION_TWEAK",
        ],
    )
    parts = [macros.get(f"HIPBLASLT_VERSION_{name}") for name in ("MAJOR", "MINOR", "PATCH")]
    # All three or nothing: a partial read would render as "1.4.?" and then be
    # reported as a version mismatch rather than as the missing data it is.
    if any(part is None for part in parts):
        return None
    core = ".".join(parts)
    tweak = macros.get("HIPBLASLT_VERSION_TWEAK")
    return f"{core}-{tweak}" if tweak else core


def rccl_version(section):
    macros = C.parse_version_header(section, ["NCCL_MAJOR", "NCCL_MINOR", "NCCL_PATCH"])
    if not macros:
        return None
    return ".".join(macros.get(f"NCCL_{part}", "?") for part in ("MAJOR", "MINOR", "PATCH"))


def verify_dockerfile(family, version, in_image_text, in_image_name):
    """Compare the committed release Dockerfile with the image's baked-in copy."""
    path = C.dockerfile_for(family, version)
    rel = path.relative_to(C.ROOT).as_posix()
    if not in_image_text:
        return {"path": rel, "status": "absent-in-image", "in_image_name": in_image_name}
    if not path.exists():
        return {"path": rel, "status": "missing-in-repo", "in_image_name": in_image_name}

    def normalise(text):
        return [line.rstrip() for line in text.strip().splitlines()]

    repo_lines = normalise(path.read_text())
    image_lines = normalise(in_image_text)
    if repo_lines == image_lines:
        return {"path": rel, "status": "match", "in_image_name": in_image_name}
    repo_set, image_set = set(repo_lines), set(image_lines)
    only_repo = len([line for line in repo_lines if line not in image_set])
    only_image = len([line for line in image_lines if line not in repo_set])
    return {
        "path": rel,
        "status": "differs",
        "in_image_name": in_image_name,
        "repo_lines": len(repo_lines),
        "image_lines": len(image_lines),
        "lines_only_in_repo": only_repo,
        "lines_only_in_image": only_image,
    }


def build_snapshot(
    image,
    version,
    family,
    sections,
    image_id,
    created,
    content_size,
    size_display,
    probed=None,
    digests=None,
    compressed_size=None,
    store=None,
):
    # The build-time manifest is not always what ships. rocm/jax-training:maxtext-v26.6
    # records transformers 5.14.1 in /workspace/.manifest/requirements.txt, but the
    # MaxDiffusion stage runs afterwards and pins it back to 4.57.3 -- which is what
    # the release notes document, because it is what a user actually gets. So the live
    # `pip list` is authoritative and the manifest is kept for provenance; where they
    # disagree, the divergence is itself worth a note in the docs.
    pip_manifest = C.parse_pip_list(sections.get("requirements", ""))
    pip_live = C.parse_pip_list(sections.get("pip_live", ""))
    pip = pip_live or pip_manifest
    divergences = {
        name: {"manifest": pip_manifest[name], "installed": pip_live[name]}
        for name in sorted(set(pip_manifest) & set(pip_live))
        if pip_manifest[name] != pip_live[name]
    }
    env = C.parse_env(sections.get("env", ""))
    repos = {}
    for line in sections.get("workspace_repos", "").splitlines():
        fields = line.split()
        if len(fields) == 2:
            repos[fields[0]] = fields[1]

    python_version = None
    match = re.search(r"(\d+\.\d+\.\d+)", sections.get("python", ""))
    if match:
        python_version = match.group(1)

    native = {}
    hipblaslt = hipblaslt_version(sections.get("hipblaslt", ""))
    if hipblaslt:
        native["hipblaslt"] = hipblaslt
    rccl = rccl_version(sections.get("rccl", ""))
    if rccl:
        native["rccl"] = rccl

    build_commit = repos.get("Primus")

    return {
        "schema_version": C.SCHEMA_VERSION,
        "source": "image",
        "version": version,
        "family": family,
        "image": image,
        "probed_image": probed if probed and probed != image else None,
        "repo_digests": digests or [],
        "image_id": image_id,
        "built": created,
        "size": size_display,
        "content_size_bytes": content_size,
        "compressed_size_bytes": compressed_size,  # from the registry: the same on every host
        "docker_store": store,  # where `size` was measured: containerd, graphdriver:*, podman
        "manifest_version": sections.get("manifest_version", "").strip() or None,
        "build_commit": build_commit,
        "build_commit_short": build_commit[:8] if build_commit else None,
        "python": python_version,
        "pip": pip,
        "pip_source": "installed" if pip_live else "manifest",
        "pip_manifest_divergences": divergences,
        "dpkg": C.parse_dpkg(sections.get("dpkg", "")),
        "env": env,
        "native": native,
        "workspace_repos": repos,
        "rocm_path": sections.get("rocm_path", "").strip() or None,
        "dockerfile": verify_dockerfile(
            family, version, sections.get("dockerfile", ""), sections.get("dockerfile_name", "").strip()
        ),
    }


def write_dockerfile(family, version, sections):
    """Save the image's baked-in Dockerfile as the release Dockerfile.

    Returns a message. An existing file is left alone: if it matches there is
    nothing to do, and if it differs the comparison reports the blocker.
    """
    text = sections.get("dockerfile", "")
    path = C.dockerfile_for(family, version)
    rel = path.relative_to(C.ROOT).as_posix()
    if not text.strip():
        return f"not written: the image has no Dockerfile under {C.MANIFEST_DIR}"
    if path.exists():
        return f"kept the existing {rel}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip("\n") + "\n")
    return f"wrote {rel} from the image"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", help="Release version, e.g. v26.7")
    parser.add_argument(
        "--family", choices=sorted(C.FAMILIES), help="Image family (inferred from --publish-as or --image)"
    )
    parser.add_argument(
        "--image", help="Image to probe, e.g. a CI tag; defaults to the published tag of the family"
    )
    parser.add_argument(
        "--publish-as",
        help="Tag the image is released as; the snapshot and the notes use it (default: --image)",
    )
    parser.add_argument(
        "--expect-digest", help="sha256 digest the probed image must carry (one of its RepoDigests)"
    )
    parser.add_argument(
        "--write-dockerfile",
        action="store_true",
        help="save the image's Dockerfile as the release Dockerfile when it is not committed yet",
    )
    parser.add_argument(
        "--dockerfile-version",
        help="Version to use when locating the in-repo Dockerfile (defaults to --version)",
    )
    args = parser.parse_args()

    family = args.family
    for ref in (args.publish_as, args.image):
        family = family or (C.family_for_image(ref) if ref else None)
    if not family:
        parser.error("could not infer --family; pass it explicitly")
    if not args.version:
        parser.error("--version is required")

    published = args.publish_as or args.image or C.image_for(family, args.version)
    image = args.image or published
    if published != C.image_for(family, args.version):
        print(f"NOTE: {published} is not the family convention {C.image_for(family, args.version)}")
    print(f"Probing {image} as {published} (family={family}, version={args.version})")

    info = inspect_image(image)
    image_id, created, content_size, size_display, digests = (
        info["image_id"],
        info["created"],
        info["content_size"],
        info["size_display"],
        info["digests"],
    )
    if args.expect_digest:
        want = digest_of(args.expect_digest)
        if want not in {digest_of(d) for d in digests}:
            raise SystemExit(
                f"ERROR: {image} is not the expected build: want {want}, has {', '.join(digests) or 'no digest'}. "
                "Pull the tag again or probe by digest."
            )
    sections = probe_container(image)
    if not sections.get("requirements"):
        raise SystemExit(
            f"ERROR: {image} has no {C.MANIFEST_DIR}/requirements.txt. "
            "Images older than v26.3 predate the manifest and cannot be probed."
        )

    dockerfile_note = write_dockerfile(family, args.version, sections) if args.write_dockerfile else None
    snapshot = build_snapshot(
        published,
        args.version,
        family,
        sections,
        image_id,
        created,
        content_size,
        size_display,
        probed=image,
        digests=digests,
        compressed_size=info["compressed_size"],
        store=info["store"],
    )
    if args.dockerfile_version:
        snapshot["dockerfile"] = verify_dockerfile(
            family,
            args.dockerfile_version,
            sections.get("dockerfile", ""),
            sections.get("dockerfile_name", "").strip(),
        )

    path = C.save_snapshot(snapshot)
    print(f"  packages       {len(snapshot['pip'])} (from {snapshot['pip_source']})")
    if snapshot["pip_manifest_divergences"]:
        names = ", ".join(sorted(snapshot["pip_manifest_divergences"]))
        print(f"  post-manifest  {len(snapshot['pip_manifest_divergences'])} changed after capture: {names}")
    compressed = snapshot["compressed_size_bytes"]
    print(
        f"  id / built     {snapshot['image_id']} / {snapshot['built']} / {snapshot['size']} on disk"
        + (f", {compressed / 1e9:.1f} GB compressed" if compressed else "")
        + f" ({snapshot['docker_store']} store)"
    )
    print(f"  python         {snapshot['python']}")
    print(f"  native         {snapshot['native']}")
    print(f"  build commit   {snapshot['build_commit_short']}")
    print(f"  manifest       {snapshot['manifest_version']}")
    if dockerfile_note:
        print(f"  dockerfile     {dockerfile_note}")
    print(f"  dockerfile     {snapshot['dockerfile']['status']} ({snapshot['dockerfile']['path']})")
    print(f"  wrote          {path.relative_to(C.ROOT)}")

    if snapshot["dockerfile"]["status"] == "differs":
        print("\nWARNING: the committed Dockerfile is not what this image was built from.")
        return 1
    if snapshot["dockerfile"]["status"] == "missing-in-repo":
        print(
            "\nNOTE: no release Dockerfile committed yet; re-run with --write-dockerfile to save the image's."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
