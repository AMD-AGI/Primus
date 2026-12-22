#!/bin/bash
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

path_prepend_unique() {
    local var_name="$1"
    shift
    local current="${!var_name:-}"
    local result=""
    local entry candidate
    local -a entries=()

    IFS=':' read -r -a entries <<< "$current"

    for candidate in "$@"; do
        [[ -n "$candidate" && -d "$candidate" ]] || continue
        case ":$result:" in
            *":$candidate:"*) ;;
            *) result="${result:+$result:}$candidate" ;;
        esac
    done

    for entry in "${entries[@]}"; do
        [[ -n "$entry" ]] || continue
        case ":$result:" in
            *":$entry:"*) ;;
            *) result="${result:+$result:}$entry" ;;
        esac
    done

    printf -v "$var_name" '%s' "$result"
    # shellcheck disable=SC2163
    export "$var_name"
}

path_append_unique() {
    local var_name="$1"
    shift
    local result="${!var_name:-}"
    local candidate

    for candidate in "$@"; do
        [[ -n "$candidate" && -d "$candidate" ]] || continue
        case ":$result:" in
            *":$candidate:"*) ;;
            *) result="${result:+$result:}$candidate" ;;
        esac
    done

    printf -v "$var_name" '%s' "$result"
    # shellcheck disable=SC2163
    export "$var_name"
}

ensure_rocm_ld_library_path() {
    local rocm_root="${ROCM_HOME:-/opt/rocm}"
    local rocm_lib="${rocm_root}/lib"

    if [[ ! -d "$rocm_lib" ]]; then
        rocm_lib="$(compgen -G '/opt/rocm-*/lib' | head -n1 || true)"
    fi

    if [[ -n "$rocm_lib" ]]; then
        path_prepend_unique LD_LIBRARY_PATH "$rocm_lib"
    fi
}

# Split a ':'-separated list into the array named by $2, keeping empty entries ("a:" is "a" and ""); an empty
# string is no entries.
_pythonpath_split() {
    local _s="$1"
    local -n _out="$2"
    _out=()
    [[ -n "$_s" ]] || return 0
    while :; do
        _out+=("${_s%%:*}")
        [[ "$_s" == *:* ]] || break
        _s="${_s#*:}"
    done
}

# Remove the first run of entries of the array named by $1 that equals the array named by $2.
_pythonpath_remove_run() {
    local -n _arr="$1" _sub="$2"
    local n=${#_arr[@]} m=${#_sub[@]} i j same
    (( m > 0 )) || return 0
    for (( i = 0; i + m <= n; i++ )); do
        same=1
        for (( j = 0; j < m; j++ )); do
            [[ "${_arr[i + j]}" == "${_sub[j]}" ]] || { same=0; break; }
        done
        if (( same )); then
            _arr=("${_arr[@]:0:i}" "${_arr[@]:i+m}")
            return 0
        fi
    done
}

# Put the paths in $1 (one or more, separated by ':') at the front of PYTHONPATH, for --pythonpath_first. A run of
# the same entries already in PYTHONPATH is moved rather than repeated; other entries keep their order, empty entries
# (the working directory) included. An empty $1 leaves PYTHONPATH unchanged.
pythonpath_put_first() {
    local first="${1:-}"
    [[ -n "$first" ]] || return 0
    # shellcheck disable=SC2034  # first_entries is read through the name reference of the helper
    local -a path_entries=() first_entries=()
    local rest
    _pythonpath_split "${PYTHONPATH:-}" path_entries
    _pythonpath_split "$first" first_entries
    _pythonpath_remove_run path_entries first_entries
    rest=$(IFS=:; printf '%s' "${path_entries[*]}")
    if (( ${#path_entries[@]} > 0 )); then
        export PYTHONPATH="${first}:${rest}"
    else
        export PYTHONPATH="$first"
    fi
}
