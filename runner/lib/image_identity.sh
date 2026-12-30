#!/bin/bash
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# Image identity: the content digest of the image a run used. A tag is not
# identity -- a rebuilt v26.11 reads identically to the old one.
#
# NOT part of lib/common.sh, which installs a `trap ... EXIT INT TERM` and
# exports the logging environment when sourced; auto_benchmark has its own
# EXIT trap and neither caller should inherit that to read a digest.
#
# It only READS. The launcher pulls; perf and auto_benchmark report what is
# local and must not reach the network.
###############################################################################

if [[ -n "${__PRIMUS_IMAGE_IDENTITY_SOURCED:-}" ]]; then
    return 0
fi
__PRIMUS_IMAGE_IDENTITY_SOURCED=1

# Strip what only one runtime spells out, so two spellings of an image compare
# and record alike. `library/` is Docker Hub's implied namespace -- podman
# writes `docker.io/library/ubuntu` where docker writes `ubuntu` -- and only
# Docker Hub's, so it comes off only when the name carries no registry of its
# own (a first segment with a dot or port, or `localhost`).
_primus_normalise_repo() {
    local repo="${1:-}"
    repo="${repo#index.docker.io/}"
    repo="${repo#docker.io/}"
    case "${repo%%/*}" in
        *.* | *:* | localhost) ;;  # a real registry; `library/` there is real too
        library) repo="${repo#library/}" ;;
    esac
    printf '%s' "$repo"
}

# resolve_image_digest <image> [runtime]
#
# Prints the digest, or nothing when it cannot be read -- absent image, missing
# runtime, broken inspect. Nothing rather than a sentinel like "unknown",
# which reads as a value; the one caller wanting prose formats it itself.
#
# Preference: the repo digest matching the image, then any repo digest, then
# the config digest prefixed `local:`.
resolve_image_digest() {
    local image="${1:-}"
    local runtime="${2:-docker}"

    [[ -n "$image" ]] || return 0
    command -v "$runtime" >/dev/null 2>&1 || return 0

    # ONE inspect: read apart, a pull landing between them pairs one image's
    # digest with another's id.
    #
    # `.ID`, not `.Id`. docker takes either; podman takes `.Id` alone but not
    # beside `println`, which renders the data as interface{} where only the
    # real field name resolves. It fails by writing to stderr and exiting 0,
    # so the redirect below erases it and this returns nothing, silently.
    # Verified on podman 3.4.4 and docker 29.1.2.
    local image_id="" line first=1
    local -a repo_digests=()
    while IFS= read -r line; do
        if [[ $first -eq 1 ]]; then
            image_id="$line"
            first=0
            continue
        fi
        if [[ -n "$line" ]]; then
            repo_digests+=("$line")
        fi
    done < <("$runtime" image inspect --format \
        '{{println .ID}}{{range .RepoDigests}}{{println .}}{{end}}' "$image" 2>/dev/null || true)

    # The repository this reference names, with any tag removed. The last
    # path segment is checked for ':' so a registry port is not read as a tag.
    local repo="${image%%@*}"
    case "${repo##*/}" in
        *:*) repo="${repo%:*}" ;;
    esac

    # BOTH sides, because the runtimes disagree in opposite directions: docker
    # reports a Docker Hub digest short whatever name was used, podman reports
    # it qualified. One side only leaves `rocm/primus:v26.11` matching nothing
    # on a podman host, recording `local:` for a pullable image. The normalised
    # form is also what is PRINTED, so one image has one identity whichever
    # runtime read it; the short form is still pullable.
    local repo_short
    repo_short="$(_primus_normalise_repo "$repo")"

    # Several registries means several repo digests, so the entry whose
    # repository matches wins over an arbitrary one.
    local entry entry_short
    for entry in ${repo_digests[@]+"${repo_digests[@]}"}; do
        entry_short="$(_primus_normalise_repo "$entry")"
        if [[ "$entry_short" == "${repo_short}@"* ]]; then
            printf '%s\n' "$entry_short"
            return 0
        fi
    done

    # Nothing matched, but an entry exists: a local re-tag of something
    # pullable, which is how a sweep gets pinned. Its content digest is still
    # the truth about what runs, where `local:` would claim the opposite.
    if [[ ${#repo_digests[@]} -gt 0 ]]; then
        _primus_normalise_repo "${repo_digests[0]}"
        printf '\n'
        return 0
    fi

    # No repo digest at all: a locally built image. The config digest is exact
    # here, and the prefix stops it reading as something pullable.
    if [[ -n "$image_id" ]]; then
        # podman reports the id as bare hex where docker prefixes it.
        [[ "$image_id" == sha256:* ]] || image_id="sha256:${image_id}"
        printf 'local:%s\n' "$image_id"
    fi
    return 0
}
