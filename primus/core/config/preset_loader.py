###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
from typing import Dict, Union

from primus.configs import models as MODELS_ROOT
from primus.core.config.merge_utils import deep_merge
from primus.core.config.yaml_loader import parse_yaml


def _strictly_inside(path: str, parent: str) -> bool:
    """Whether absolute ``path`` lies inside absolute ``parent`` and is not ``parent`` itself."""
    return path != parent and os.path.commonpath([path, parent]) == parent


class PresetLoader:
    """
    Load framework-aware presets (models, modules) with full extends support.

    Usage:
      preset = PresetLoader.load("llama2_7B", framework="megatron")
    """

    # file suffixes a preset name may carry; any other name gets .yaml
    _SUFFIXES = (".yaml", ".yml")

    @staticmethod
    def preset_path(
        name: Union[str, os.PathLike],
        framework: str,
        config_type: str = "models",
        in_category: bool = False,
    ) -> str:
        """
        Absolute path of primus/configs/<config_type>/<framework>/<name>[.yaml] (the file ``load``
        reads; it may not exist). A name ending in .yaml or .yml (case-sensitive) is used as is;
        any other gets .yaml. ``framework`` and ``config_type`` are joined as given (a nested one
        such as ``megatron/diffusion`` works).

        Raises TypeError for a name that is not a str or str os.PathLike, and ValueError for a
        path outside primus/configs. With ``in_category``, ValueError also when the category
        directory primus/configs/<config_type>/<framework>/ is not strictly inside
        primus/configs/<config_type>/ (e.g. ``framework='..'``, ``'megatron/..'`` or
        ``'../modules/megatron'``), when primus/configs/<config_type>/ is not strictly inside
        primus/configs, when the name leaves the category (e.g. through ``..`` or a symlink, checked
        both lexically and on the resolved path), and
        for a name whose file stem is empty or only dots and spaces (e.g. ``''``, ``'.yaml'``,
        ``'foo/'``, ``'.'``, ``'...'``). It checks paths only, not
        that the category or the file exists (``load`` raises FileNotFoundError for a missing one).
        With ``in_category`` the path returned is the resolved one (symlinks followed), the path
        the check ran on, so a caller that reads it reads the file that was checked.
        """
        name = os.fspath(name) if isinstance(name, os.PathLike) else name
        if not isinstance(name, str):
            raise TypeError(
                f"[Primus] preset name must be a str or a str os.PathLike, not {type(name).__name__}"
            )
        filename = name if name.endswith(PresetLoader._SUFFIXES) else f"{name}.yaml"

        # Resolve base directory: primus/configs
        # MODELS_ROOT.__file__ -> primus/configs/models/__init__.py
        models_dir = os.path.dirname(MODELS_ROOT.__file__)
        configs_root = os.path.dirname(models_dir)

        preset_path = os.path.join(configs_root, config_type, framework, filename)
        # Validate that the path stays within configs_root
        abs_preset_path = os.path.abspath(preset_path)
        abs_configs_root = os.path.abspath(configs_root)
        if os.path.commonpath([abs_preset_path, abs_configs_root]) != abs_configs_root:
            raise ValueError(f"[Primus] Invalid preset path: path traversal detected for '{preset_path}'.")
        if in_category:
            stem = os.path.basename(filename)
            for suffix in PresetLoader._SUFFIXES:
                if stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            if not stem.strip(". "):
                raise ValueError(f"[Primus] Invalid preset name {name!r}: no file name")
            # the category is primus/configs/<config_type>/<framework>/: <config_type> strictly inside
            # primus/configs, <framework> strictly inside it (so '..', 'megatron/..' or
            # '../modules/megatron' cannot point at another directory)
            # realpath: a symlink under primus/configs cannot point the category (or the file)
            # elsewhere
            real_root = os.path.realpath(configs_root)
            type_dir = os.path.realpath(os.path.join(configs_root, config_type))
            category = os.path.realpath(os.path.join(type_dir, framework))
            if not _strictly_inside(type_dir, real_root):
                raise ValueError(
                    f"[Primus] Invalid preset config_type {config_type!r}: not a path strictly inside "
                    "primus/configs/"
                )
            if not _strictly_inside(category, type_dir):
                raise ValueError(
                    f"[Primus] Invalid preset category {config_type!r}/{framework!r}: not a path strictly "
                    f"inside primus/configs/{config_type}/"
                )
            # the file as the filesystem resolves it (symlinks followed before ".."), checked against
            # the category resolved the same way; that resolved path is the one returned, so the file
            # checked is the file read (abspath collapses ".." lexically and could name another one)
            real_preset_path = os.path.realpath(preset_path)
            if os.path.commonpath([real_preset_path, category]) != category:
                raise ValueError(
                    f"[Primus] Invalid preset name {name!r}: it leaves primus/configs/{config_type}/{framework}/"
                )
            # lexically too: a name whose ".." leaves the category without a symlink
            if not _strictly_inside(
                abs_preset_path, os.path.abspath(os.path.join(configs_root, config_type, framework))
            ):
                raise ValueError(
                    f"[Primus] Invalid preset name {name!r}: it leaves primus/configs/{config_type}/{framework}/"
                )
            return real_preset_path
        return abs_preset_path

    @staticmethod
    def load(
        name: Union[str, os.PathLike], framework: str, config_type: str = "models", in_category: bool = False
    ) -> Dict:
        """
        Load:
            primus/configs/<config_type>/<framework>/<name>[.yaml]

        And automatically resolve:
            - extends: [...]
            - nested extends
            - deep merge
            - env replacement

        Raises TypeError / ValueError as ``preset_path`` does (a name that is not a str, a path
        outside primus/configs; with ``in_category``, also a name or category that leaves
        primus/configs/<config_type>/<framework>/, and the file read is the resolved one checked),
        and FileNotFoundError when the file does not exist. ``in_category`` is off by default (the
        launcher's resolution as before).
        """
        abs_preset_path = PresetLoader.preset_path(name, framework, config_type, in_category=in_category)

        if not os.path.exists(abs_preset_path):
            raise FileNotFoundError(
                f"[Primus] Preset '{name}' not found for framework '{framework}' in '{config_type}'.\n"
                f"Expected: {abs_preset_path}"
            )

        preset = parse_yaml(abs_preset_path)

        return preset

    @staticmethod
    def merge_with_user_params(preset: Dict, params: Dict) -> Dict:
        """
        Combine:
            - model preset (base)
            - user params (override)
        """
        return deep_merge(preset, params)
