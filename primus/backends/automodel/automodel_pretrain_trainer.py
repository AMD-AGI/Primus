###############################################################################
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""
AutoModelPretrainTrainer: Primus wrapper for AutoModel diffusion
pre-training.

Thin-wrapper pattern (same as ``MaxTextPretrainTrainer`` /
``TorchTitanPretrainTrainer``): AutoModel owns FSDP2, the dataloader, the
optimizer and checkpointing internally, so this trainer only

    backend_args (SimpleNamespace)
        -> patches (``before_train``)
        -> cleaned dict
        -> temp YAML
        -> AutoModel ``parse_args_and_load_config`` (-> ConfigNode)
        -> ``TrainDiffusionRecipe``

and then delegates ``setup()`` / ``run_train_validation_loop()`` to the recipe.

By routing through AutoModel's own loader we inherit its config semantics
(``_target_``/``_fn`` resolution, the ``wandb.enable`` toggle, ...) and stay
agnostic to AutoModel internals.

Primus-side behaviour (numerics, sharding repairs, profiling, per-model wiring)
is added as patches under ``primus.backends.automodel.patches`` rather
than by editing this module, so which models are supported is a property of
that package, not of this trainer. See its docstring for how to add one. Their
settings are the ``primus_*`` sections of the params (see ``options``), which
AutoModel never sees.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import os
from types import SimpleNamespace
from typing import Any, Optional

from primus.core.trainer.base_trainer import BaseTrainer
from primus.core.utils.module_utils import error_rank_0, log_rank_0, warning_rank_0


class AutoModelPretrainTrainer(BaseTrainer):
    """Trainer class for AutoModel diffusion pre-training."""

    def __init__(self, backend_args: Any = None, **kwargs):
        # The core runtime instantiates every trainer with BaseModule-style context
        # kwargs (module_name, primus_config, module_rank, ...). Accept and forward
        # them so BaseTrainer can filter them cooperatively; the previous signature
        # raised TypeError on that path.
        super().__init__(backend_args=backend_args, **kwargs)
        # BaseTrainer drops these kwargs for a trainer that is not a BaseModule, and the
        # patches run in init() need the experiment directory from primus_config.
        self._primus_config = kwargs.get("primus_config")
        self._recipe: Optional[Any] = None
        log_rank_0("Initialized AutoModelPretrainTrainer")

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def setup(self):
        """Optional pre-init phase (kept for API symmetry)."""
        log_rank_0("AutoModelPretrainTrainer.setup()")

    def init(self):
        """Build the AutoModel recipe from Primus params and set it up."""
        log_rank_0("AutoModelPretrainTrainer.init() - building AutoModel recipe")

        from nemo_automodel.components.config._arg_parser import (
            parse_args_and_load_config,
        )
        from nemo_automodel.recipes.diffusion.train import TrainDiffusionRecipe

        from primus.backends.automodel import options
        from primus.backends.automodel.argument_builder import (
            export_params_to_yaml,
            namespace_to_dict,
            strip_primus_keys,
        )

        options.load(self.backend_args)
        self._apply_patches()

        params_dict = strip_primus_keys(namespace_to_dict(self.backend_args))

        # Delegate config materialization to AutoModel's own loader (argv=[] so
        # Primus's process argv is never re-parsed).
        yaml_path = export_params_to_yaml(params_dict)
        try:
            cfg = parse_args_and_load_config(yaml_path, argv=[])
        finally:
            try:
                os.unlink(yaml_path)
            except OSError as e:
                error_rank_0(f"AutoModelPretrainTrainer: failed to delete temp YAML {yaml_path}: {e}")

        self._recipe = TrainDiffusionRecipe(cfg)
        self._recipe.setup()
        log_rank_0("AutoModel recipe initialized successfully")

    def _apply_patches(self):
        """Run this backend's registered patches.

        Timing is the whole point: patches must land before ``TrainDiffusionRecipe``
        builds the transformer -- i.e. before ``set_attention_backend`` and the
        first forward. A patch applied after that would silently miss the module
        it meant to replace.

        AutoModel is already imported by then (``init`` imports the recipe first),
        so a patch replaces a name where it is looked up when called: a class or
        module attribute, and also the recipe module's own binding when the recipe
        imported the name directly.

        They also run before the AutoModel config is built from ``backend_args``,
        so a patch can set the AutoModel key its feature depends on (the linear
        swaps need ``model.transformer_engine_linear``) instead of leaving the
        user to know about it.

        ``before_train`` is the phase for that, matching ``MegatronBridgeBaseTrainer``
        which also runs its patches while constructing the trainer. Note this is
        distinct from ``setup()`` above, which is a trainer lifecycle method.
        """
        # Importing the package is what registers the patches (auto-discovery),
        # and with them the settings each one reads.
        import primus.backends.automodel.patches  # noqa: F401
        from primus.backends.automodel import options
        from primus.core.patches import run_patches

        unknown = options.undeclared()
        if unknown:
            warning_rank_0(
                f"AutoModelPretrainTrainer: no Primus feature reads {', '.join(unknown)}; "
                "ignored. Check the spelling."
            )

        try:
            backend_version = importlib_metadata.version("nemo_automodel")
        except importlib_metadata.PackageNotFoundError:
            backend_version = None

        run_patches(
            backend="automodel",
            phase="before_train",
            backend_version=backend_version,
            extra={
                # get_param()/get_args() read module_config.params by attribute,
                # so wrap backend_args the way MegatronBridgeBaseTrainer does.
                "module_config": SimpleNamespace(params=self.backend_args),
                "backend_args": self.backend_args,
                "primus_config": self._primus_config,
            },
        )

    def train(self):
        """Execute the AutoModel train/validation loop."""
        if self._recipe is None:
            raise RuntimeError("AutoModelPretrainTrainer.init() must be called before train().")
        log_rank_0("Executing AutoModel diffusion pretrain...")
        self._log_model_tflops()
        self._recipe.run_train_validation_loop()
        log_rank_0("AutoModel diffusion pretrain completed.")

    def _log_model_tflops(self):
        """Log the per-sample model FLOP count once, before the loop (``[PERF]`` line).

        Here rather than in a wrapper around the upstream loop: the recipe's model and
        dataloader config exist after ``setup()``, the setting is read for this job,
        and the line is written once, on rank 0. A failure is a warning, never an error.
        """
        try:
            from primus.backends.automodel.patches import (
                model_tflops_patches as model_tflops,
            )

            if not model_tflops.enabled():
                return
            line = model_tflops.perf_line(self._recipe)
        except Exception as exc:  # noqa: BLE001 -- a measurement line never ends a run
            warning_rank_0(f"AutoModelPretrainTrainer: no [PERF] line: {exc}")
            return
        if line:
            log_rank_0(line)
