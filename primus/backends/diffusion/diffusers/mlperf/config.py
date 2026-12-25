###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The ``primus_diffusion_mlperf`` options (declared at import; the trainer imports this package through
``components.load_all`` before ``options.validate()``).

====================== ==================================================================================
``enable``             MLPerf mode: validation, mllog, warm-up, stop at the target. Off: no other key may be set.
``target_eval_loss``   0.586: stop (RUN_STOP success) when the validation loss is at or below it
``eval_interval_samples`` 262144: evaluate every ceil(this / global batch size) steps
``eval_total_samples`` 29696: every evaluation must consume exactly this many samples (all ranks together)
``train_samples``      1099776: asserted against the training set
``warmup_train_steps`` / ``warmup_val_steps``  steps run before RUN_START and then undone (no optimizer update)
``output_file``        the mllog file (default ``<training.output_dir>/mlperf_compliance.log``)
``log_exists``         ``refuse`` (default): a log file that is not empty is refused, by every rank at setup and by
                       rank 0 where it opens the file (after a barrier). ``append``: the run appends to it; only for a
                       launcher that records the file size before each trial and cuts the trial's part out afterwards
                       (``run_with_docker_slurm.sh``)
``clear_caches``       the cache_clear value the log states; set it to what the launcher really did (required)
``eval_batch_size``    micro-batch of the validation pass (default: ``primus_diffusion_data.batch_size``)
``warmup_text_len`` / ``warmup_latent_size``  256 / 32: shapes of the synthetic warm-up batches (no dataset is read)
``config_filename``    name of the submission config (a required disclosure key)
``submission_*``       division (closed), org, platform, status (onprem), poc_name, poc_email
====================== ==================================================================================

The lowest numerical precision disclosure (linear, attention, communication) is derived from
``primus_diffusion_precision`` / ``_attention`` / ``_parallel``, never written by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from primus.backends.diffusion.diffusers import options

SECTION = "primus_diffusion_mlperf"
KEYS = (
    "enable",
    "target_eval_loss",
    "eval_interval_samples",
    "eval_total_samples",
    "train_samples",
    "warmup_train_steps",
    "warmup_val_steps",
    "output_file",
    "log_exists",
    "clear_caches",
    "eval_batch_size",
    "warmup_text_len",
    "warmup_latent_size",
    "config_filename",
    "submission_division",
    "submission_org",
    "submission_platform",
    "submission_status",
    "submission_poc_name",
    "submission_poc_email",
)
options.declare(SECTION, *KEYS)

LOG_EXISTS = ("refuse", "append")
DIVISIONS = ("closed", "open")
STATUSES = ("onprem", "cloud", "research")


@dataclass(frozen=True)
class MlperfConfig:
    enable: bool = False
    target_eval_loss: float = 0.586
    eval_interval_samples: int = 262_144
    eval_total_samples: int = 29_696
    train_samples: int = 1_099_776
    warmup_train_steps: int = 0
    warmup_val_steps: int = 0
    output_file: Optional[str] = None
    log_exists: str = "refuse"
    clear_caches: Optional[bool] = None
    eval_batch_size: Optional[int] = None
    warmup_text_len: int = 256
    warmup_latent_size: int = 32
    config_filename: Optional[str] = None
    submission_division: str = "closed"
    submission_org: str = "reference"
    submission_platform: str = "reference"
    submission_status: str = "onprem"
    submission_poc_name: str = "reference"
    submission_poc_email: str = "reference"

    @classmethod
    def from_options(cls) -> "MlperfConfig":
        """Read and validate the section. Raises ``ValueError`` (naming the key) on any bad or ignored setting."""
        p, d = SECTION + ".", cls()
        enable = options.flag(p + "enable", False)
        if not enable:
            stray = sorted(k for k in KEYS if k != "enable" and options.get(p + k) is not None)
            if stray:
                raise ValueError(
                    f"{SECTION}.{', '.join(stray)} set but {SECTION}.enable is not true: they would be ignored"
                )
            return d
        cfg = cls(
            enable=True,
            target_eval_loss=options.number(p + "target_eval_loss", d.target_eval_loss),
            eval_interval_samples=options.integer(p + "eval_interval_samples", d.eval_interval_samples),
            eval_total_samples=options.integer(p + "eval_total_samples", d.eval_total_samples),
            train_samples=options.integer(p + "train_samples", d.train_samples),
            warmup_train_steps=options.integer(p + "warmup_train_steps", d.warmup_train_steps),
            warmup_val_steps=options.integer(p + "warmup_val_steps", d.warmup_val_steps),
            output_file=options.get(p + "output_file"),
            log_exists=options.string(p + "log_exists", d.log_exists),
            clear_caches=(
                options.flag(p + "clear_caches") if options.get(p + "clear_caches") is not None else None
            ),
            eval_batch_size=options.integer(p + "eval_batch_size", None),
            warmup_text_len=options.integer(p + "warmup_text_len", d.warmup_text_len),
            warmup_latent_size=options.integer(p + "warmup_latent_size", d.warmup_latent_size),
            config_filename=options.get(p + "config_filename"),
            submission_division=options.string(p + "submission_division", d.submission_division),
            submission_org=options.string(p + "submission_org", d.submission_org),
            submission_platform=options.string(p + "submission_platform", d.submission_platform),
            submission_status=options.string(p + "submission_status", d.submission_status),
            submission_poc_name=options.string(p + "submission_poc_name", d.submission_poc_name),
            submission_poc_email=options.string(p + "submission_poc_email", d.submission_poc_email),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        p = SECTION + "."
        if not self.target_eval_loss > 0:
            raise ValueError(f"{p}target_eval_loss must be > 0, got {self.target_eval_loss}")
        for name, low in (
            ("eval_interval_samples", 1),
            ("eval_total_samples", 1),
            ("train_samples", 1),
            ("warmup_train_steps", 0),
            ("warmup_val_steps", 0),
        ):
            if getattr(self, name) < low:
                raise ValueError(f"{p}{name} must be >= {low}, got {getattr(self, name)}")
        if self.eval_batch_size is not None and self.eval_batch_size < 1:
            raise ValueError(f"{p}eval_batch_size must be >= 1, got {self.eval_batch_size}")
        if self.warmup_text_len < 1 or self.warmup_latent_size < 2 or self.warmup_latent_size % 2:
            raise ValueError(
                f"{p}warmup_text_len must be >= 1 and {p}warmup_latent_size an even number >= 2 "
                f"(got {self.warmup_text_len}, {self.warmup_latent_size})"
            )
        if self.log_exists not in LOG_EXISTS:
            raise ValueError(f"{p}log_exists must be one of {LOG_EXISTS}, got {self.log_exists!r}")
        if self.clear_caches is None:
            raise ValueError(
                f"{p}clear_caches is required in MLPerf mode: the log states whether the caches were cleared, so "
                "set it to what the launcher really did (true / false)"
            )
        if not (self.config_filename and str(self.config_filename).strip()):
            raise ValueError(
                f"{p}config_filename is required in MLPerf mode (the submission config file name)"
            )
        if self.submission_division not in DIVISIONS:
            raise ValueError(
                f"{p}submission_division must be one of {DIVISIONS}, got {self.submission_division!r}"
            )
        if self.submission_status not in STATUSES:
            raise ValueError(
                f"{p}submission_status must be one of {STATUSES}, got {self.submission_status!r}"
            )

    def check_objective_options(self) -> None:
        """The objective options the Flux MLPerf objective ignores must not be set next to it. The objective's own
        check (it refuses the same keys whenever it is built); this call is the early one, at setup."""
        from primus.backends.diffusion.diffusers.models.flux.objective import (
            check_objective_options,
        )

        check_objective_options()
