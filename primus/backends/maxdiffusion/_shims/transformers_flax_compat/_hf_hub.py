###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Keep MaxDiffusion's Hub downloads working on huggingface_hub >= 1.

transformers 5 requires huggingface_hub >= 1, which removed ``use_auth_token``,
``resume_download`` and (in 2.x) ``proxies``. MaxDiffusion still passes them on
every ``from_pretrained`` / ``load_config``, so loading the FLUX or WAN VAE and
transformer fails with ``TypeError: hf_hub_download() got an unexpected keyword
argument 'use_auth_token'``. Only the names MaxDiffusion modules imported are
wrapped; ``huggingface_hub`` itself is left alone.
"""

import functools
import inspect

import huggingface_hub

_WRAPPED = ("hf_hub_download", "snapshot_download")
_REMOVED = ("resume_download", "proxies", "local_dir_use_symlinks", "force_filename")


def _tolerant(func):
    accepted = inspect.signature(func).parameters

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if "use_auth_token" not in accepted and "use_auth_token" in kwargs:
            token = kwargs.pop("use_auth_token")
            if kwargs.get("token") is None:
                kwargs["token"] = token
        for name in _REMOVED:
            if name not in accepted:
                kwargs.pop(name, None)
        return func(*args, **kwargs)

    return wrapper


def patch_module(module) -> None:
    """Wrap the huggingface_hub download functions ``module`` imported by name."""
    for name in _WRAPPED:
        func = vars(module).get(name)
        if func is not None and func is getattr(huggingface_hub, name):
            setattr(module, name, _tolerant(func))
