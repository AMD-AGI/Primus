# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""
Pytest fixtures for diffusion training tests.

The Primus logger (needed by helpers such as ``log_kv_rank_0``, which have no
stdout fallback) comes from the autouse ``setup_logger`` fixture in the parent
conftest; this module re-exports the parallel state fixture from there.
"""

from tests.unit_tests.backends.megatron.conftest import (  # noqa: F401
    init_parallel_state,
)
