###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Hub/IO helpers the vendored transformers-4.57.3 Flax loader needs.

transformers 5 deleted the Flax-only constants and a few legacy helpers and
changed some signatures. Everything here either re-exports the v5 function or
fills in the removed piece, so the vendored ``modeling_flax_utils`` keeps its
upstream call sites.
"""

from typing import Any, Dict

from transformers.utils import hub as _v5_hub

try:
    from huggingface_hub import is_offline_mode as _hf_is_offline_mode
except ImportError:  # older huggingface_hub
    from huggingface_hub import constants as _hf_constants

    def _hf_is_offline_mode() -> bool:
        return bool(_hf_constants.HF_HUB_OFFLINE)


def is_offline_mode() -> bool:
    return bool(_hf_is_offline_mode())


# Removed from transformers.utils in v5 together with the Flax classes.
FLAX_WEIGHTS_NAME = "flax_model.msgpack"
FLAX_WEIGHTS_INDEX_NAME = "flax_model.msgpack.index.json"

# 4.x-only kwargs that v5 dropped. v5's hub helpers swallow unknown kwargs as
# "deprecated", but strip them anyway so a future signature tightening is not
# a silent behaviour change.
_DROPPED_KWARGS = ("resume_download", "_commit_hash")


def _strip(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k not in _DROPPED_KWARGS}


def is_safetensors_available() -> bool:
    # safetensors is a hard dependency of transformers 5.
    return True


def is_remote_url(url_or_filename) -> bool:
    from urllib.parse import urlparse

    return urlparse(str(url_or_filename)).scheme in ("http", "https")


def download_url(url, proxies=None):
    # 4.x deprecated loading weights from a bare URL and 5.x removed it. Nothing
    # in MaxDiffusion uses it; fail loudly instead of reimplementing an
    # uncached, unauthenticated download path.
    raise OSError(
        f"Loading Flax weights from a URL ({url}) is not supported; pass a Hub repo id or a local directory."
    )


def cached_file(path_or_repo_id, filename, **kwargs):
    return _v5_hub.cached_file(path_or_repo_id, filename, **_strip(kwargs))


def get_checkpoint_shard_files(pretrained_model_name_or_path, index_filename, **kwargs):
    return _v5_hub.get_checkpoint_shard_files(pretrained_model_name_or_path, index_filename, **_strip(kwargs))
