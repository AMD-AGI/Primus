###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Remove model repositories from a Hugging Face hub cache, with their files.

Usage::

    python3 hf_cache_prune.py <hub dir> <repo folder>...

``<repo folder>`` is a folder name in the hub cache, such as
``models--Wan-AI--Wan2.1-T2V-14B-Diffusers``. The perf runner removes what its
automodel runs downloaded with it (lib/control.sh); it runs as root in a
container, because those files belong to the container's root.

Two cache layouts are handled. In the classic one a repository keeps its files
in its own ``blobs/``, so removing its folder frees them. In the shared one
(huggingface_hub with ``blobs/.huggingface-shared-blobs``), ``<repo>/blobs/<etag>``
is a link to ``blobs/<xx>/<sha256>`` at the top of the cache, and the
``<sha256>.refs`` next to it lists the repository files that use it, one
``<repo>/blobs/<etag>`` per line. There a repository's lines are taken out of
each ``.refs``, and a shared file goes (with its ``.refs`` and ``.lock``) only
when no line is left, so files another repository also uses stay.

Standard library only: the image's Python may not have huggingface_hub. Prints
what it removed and the space freed; exits 1 when something could not be removed.
"""

from __future__ import annotations

import os
import shutil
import sys


def _size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            total += st.st_size
    return total


def _shared_files(hub: str, repo: str) -> list[str]:
    """The shared-cache files whose ``.refs`` lists a file of ``repo``.

    The ``.refs`` files are read rather than the repository's links, so files of a
    repository whose removal was cut short are still found."""
    found = []
    blobs = os.path.join(hub, "blobs")
    if not os.path.isdir(blobs) or os.path.islink(blobs):
        return found
    for prefix in sorted(os.listdir(blobs)):
        folder = os.path.join(blobs, prefix)
        if os.path.islink(folder) or not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".refs"):
                continue
            try:
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    if any(line.startswith(repo + "/") for line in f):
                        found.append(os.path.join(folder, name[: -len(".refs")]))
            except OSError:
                continue
    return found


def _release(target: str, repo: str) -> int:
    """Drop ``repo``'s lines from ``target``'s .refs; remove the file when none is
    left. Returns the bytes freed."""
    refs = target + ".refs"
    try:
        with open(refs, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        # No bookkeeping to consult: the file may be someone else's too.
        return 0
    kept = [line for line in lines if not line.startswith(repo + "/")]
    if kept:
        if len(kept) != len(lines):
            with open(refs + ".tmp", "w", encoding="utf-8") as f:
                f.write("".join(line + "\n" for line in kept))
            os.replace(refs + ".tmp", refs)
        return 0
    freed = 0
    for path in (target, refs, target + ".lock"):
        try:
            size = os.lstat(path).st_size
            os.remove(path)
            freed += size
        except FileNotFoundError:
            pass
    try:
        os.rmdir(os.path.dirname(target))
    except OSError:
        pass  # another file is still in it
    return freed


def prune(hub: str, repos: list[str]) -> tuple[int, list[str]]:
    """Remove ``repos`` from the cache at ``hub``. Returns (bytes freed, errors)."""
    freed, errors = 0, []
    for repo in repos:
        if not repo.startswith(("models--", "datasets--", "spaces--")) or "/" in repo or repo in (".", ".."):
            errors.append(f"{repo}: not a repository folder name")
            continue
        folder = os.path.join(hub, repo)
        shared = _shared_files(hub, repo)
        if not os.path.isdir(folder) and not shared:
            continue
        repo_freed = _size(folder) if os.path.isdir(folder) else 0
        try:
            if os.path.isdir(folder):
                shutil.rmtree(folder)
            shutil.rmtree(os.path.join(hub, ".locks", repo), ignore_errors=True)
        except OSError as exc:
            errors.append(f"{repo}: {exc}")
            continue
        for target in shared:
            try:
                repo_freed += _release(target, repo)
            except OSError as exc:
                errors.append(f"{repo}: {target}: {exc}")
        freed += repo_freed
        print(f"removed {repo} ({repo_freed / 1e9:.1f} GB)")
    return freed, errors


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    hub, repos = argv[0], argv[1:]
    if not os.path.isdir(hub):
        return 0
    freed, errors = prune(hub, repos)
    print(f"freed {freed / 1e9:.1f} GB in {hub}")
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
