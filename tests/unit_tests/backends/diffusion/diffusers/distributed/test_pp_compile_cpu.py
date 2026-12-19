###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` under pipeline parallelism on gloo CPU (fp32): the compiled 1F1B (and GPipe) pipeline of the tiny Wan equals the
compiled one-process gradient accumulation (``aot_eager`` and ``inductor``, ``fullgraph: true``): the step-0 loss and every gradient
bitwise, the parameters after three AdamW steps bitwise without a clip and within 1e-6 with it; each stage holds one graph per block class,
the count is flat over the steps, no graph break is counted and the metadata dry run compiles nothing; activation checkpointing with the
backward on a fresh thread does not recompile (see ``pp_compile_worker.py``). The refusals and the policy pin are in
``test_pp_compile_unit.py``; the interleaved schedule's cases are in ``test_pp_virtual_cpu.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    pp_compile_worker as w,
)


def _spawn(case):
    result = w.spawn_case(case)
    assert result is not None and result["graphs_pipeline"] == [w.BLOCK_CLASSES] * w.STEPS, result
    return result


@pytest.mark.parametrize("case", ["pp2_aot", "pp2_inductor", "pp4_aot", "pp4_inductor"])
def test_compiled_pipeline_equals_the_compiled_single_process_run(case):
    """PP 2 and 4 x FSDP2 shard 1, M a power of two: step-0 loss and every gradient bitwise, clip norm, later losses and the parameters
    after three steps within 1e-6 (the clip coefficient regroups); one graph per block class, flat; the dry run compiles nothing.
    """
    _spawn(case)


def test_compiled_gpipe_equals_the_compiled_single_process_run():
    _spawn("pp2_gpipe_aot")


def test_without_a_clip_every_loss_and_parameter_is_bitwise_equal():
    """Nothing regroups a sum: the losses of every step and the parameters after three steps are bitwise the one-process run's."""
    result = _spawn("pp2_noclip_aot")
    assert (
        result["not_bitwise"] == []
    ), result  # only the reported clip norm regroups (within 1e-6), it is not listed


def test_compiled_pipeline_with_fsdp_shard_2_equals_the_single_process_run_within_the_pp_band():
    """FSDP2 shard 2 per stage with the policy defaults: the data-parallel sum regroups the micro-batch accumulation, so the existing PP
    band (relative 1e-5 of the tensor's scale) applies instead of bitwise equality."""
    _spawn("pp2_dp2_aot")


def test_compiled_pipeline_built_on_meta_equals_the_single_process_run():
    """``build: meta`` (the pipeline's default build): the stage is allocated by the last hook, then compiled (hook order 450 < 500)."""
    _spawn("pp2_meta_aot")


@pytest.mark.parametrize("case", ["pp2_ac_thread_aot", "pp2_ac_thread_inductor"])
def test_activation_checkpointing_with_the_backward_on_another_thread_does_not_recompile(case):
    """Every backward (and the checkpoint recompute of each block inside it) runs on a fresh thread, as the autograd device thread does on
    a GPU: the graph count stays one per block class (budget 0), equal to the one-process run's."""
    _spawn(case)
