###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch

from primus.backends.megatron.patches.te_patches.fused_adam_clip_patches import (
    _DEFERRED_SCALE,
    _build_metadata,
    _chained_step_with_device_clip,
    _clip_coeff,
    _copy_model_grads_to_decoupled,
    _defer_ddp_scale_gradients,
    _defer_expert_grad_scaling,
    _deferred_passthrough_reduce_max,
    _forget_scale_on_optimizer_zero_grad,
    _get_decoupled_grads_for_grad_norm,
    _get_grad_norm_tensor,
    _grad_norm_to_log,
    _grad_prescale,
    _install_token_grad_scale,
    _load_extension,
    _prepare_bf16_writeback,
    _settle_scale_before_prepare_grads,
    _take_deferred_scale,
    _uses_static_bf16_unity_scale,
)


@pytest.mark.parametrize(
    ("total_norm", "max_norm", "expected"),
    [
        (0.25, 1.0, 1.0),
        (1.0, 1.0, 1.0 / 1.000001),
        (2.0, 1.0, 1.0 / 2.000001),
        (8.0, 2.0, 2.0 / 8.000001),
    ],
)
def test_clip_coeff(total_norm, max_norm, expected):
    assert _clip_coeff(total_norm, max_norm) == pytest.approx(expected)


def test_grad_norm_stays_on_device(monkeypatch):
    from megatron.core.optimizer import clip_grads

    class FakeOptimizer:
        def __init__(self):
            self.grad = torch.ones(4, dtype=torch.float32)
            self.group = object()

        def get_main_grads_for_grad_norm(self):
            return [self.grad]

        def get_grad_stats_parallel_group(self):
            return self.group

    optimizer = FakeOptimizer()
    monkeypatch.setattr(
        clip_grads,
        "multi_tensor_applier",
        lambda impl, overflow, tensor_lists, per_parameter: (
            torch.tensor([3.0]),
            None,
        ),
    )

    def fake_all_reduce(value, op, group):
        assert op == torch.distributed.ReduceOp.SUM
        assert group is optimizer.group
        value.mul_(4.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    norm = _get_grad_norm_tensor(optimizer)

    assert isinstance(norm, torch.Tensor)
    assert norm.device == optimizer.grad.device
    assert torch.equal(norm, torch.tensor([6.0]))
    assert optimizer._primus_norm_overflow_buf.dtype == torch.int32


def test_chained_step_forwards_device_norm_to_each_adam(monkeypatch):
    class FakeAdam:
        pass

    class FakeChildOptimizer:
        def __init__(self, clip_grad):
            self.optimizer = FakeAdam()
            self.config = type("Config", (), {"clip_grad": clip_grad})()

        def get_parameters(self):
            return [object()]

    class FakeChainedOptimizer:
        def __init__(self):
            self.chained_optimizers = [FakeChildOptimizer(1.0), FakeChildOptimizer(2.0)]
            self.config = type("Config", (), {"log_num_zeros_in_grad": True})()
            self.stepped = False

        def prepare_grads(self):
            return False

        def grads_states_parallel_group_is_shared(self):
            return True

        def count_zeros(self):
            return 7.0

        def step_with_ready_grads(self):
            self.stepped = True
            return True

    norm = torch.tensor([3.0])
    monkeypatch.setattr(
        "primus.backends.megatron.patches.te_patches.fused_adam_clip_patches." "_get_grad_norm_tensor",
        lambda optimizer: norm,
    )
    optimizer = FakeChainedOptimizer()

    success, returned_norm, num_zeros = _chained_step_with_device_clip(optimizer, FakeAdam)

    assert success
    assert returned_norm is None
    assert num_zeros == 7.0
    assert optimizer.stepped
    assert [child.optimizer._primus_clip_norm for child in optimizer.chained_optimizers] == [norm, norm]
    assert [child.optimizer._primus_clip_max_norm for child in optimizer.chained_optimizers] == [1.0, 2.0]


def _megatron_args(monkeypatch, **kw):
    import megatron.training

    args = type("Args", (), kw)()
    monkeypatch.setattr(megatron.training, "get_args", lambda: args)


@pytest.mark.parametrize(
    ("iteration", "log_interval", "tensorboard_dir", "logged"),
    [
        (0, 1, None, True),
        (3, 5, None, False),
        (4, 5, None, True),  # Megatron logs iteration 5
        (2, 5, "/tb", True),  # TensorBoard every 3 steps
        (3, 5, "/tb", False),
        (None, 1, None, False),
    ],
)
def test_grad_norm_is_returned_on_the_steps_megatron_logs(
    monkeypatch, iteration, log_interval, tensorboard_dir, logged
):
    _megatron_args(
        monkeypatch,
        curr_iteration=iteration,
        log_interval=log_interval,
        tensorboard_dir=tensorboard_dir,
        tensorboard_log_interval=3,
    )
    got = _grad_norm_to_log(torch.tensor([3.0]))
    if logged:
        # Megatron formats it with f"{grad_norm:.3f}", which a 0-d tensor takes
        assert got.shape == () and f"{got:.3f}" == "3.000"
    else:
        assert got is None


def test_chained_step_returns_the_norm_on_a_logged_step(monkeypatch):
    _megatron_args(monkeypatch, curr_iteration=9, log_interval=10)
    adam_type = type("FakeAdam", (), {})
    child = type(
        "Child",
        (),
        {
            "optimizer": adam_type(),
            "config": type("Config", (), {"clip_grad": 1.0})(),
            "get_parameters": lambda self: [object()],
        },
    )()
    optimizer = type(
        "Chained",
        (),
        {
            "chained_optimizers": [child],
            "config": type("Config", (), {"log_num_zeros_in_grad": False})(),
            "prepare_grads": lambda self: False,
            "grads_states_parallel_group_is_shared": lambda self: True,
            "step_with_ready_grads": lambda self: True,
        },
    )()
    monkeypatch.setattr(
        "primus.backends.megatron.patches.te_patches.fused_adam_clip_patches._get_grad_norm_tensor",
        lambda optimizer: torch.tensor([2.5]),
    )
    success, norm, _ = _chained_step_with_device_clip(optimizer, adam_type)
    assert success and float(norm) == 2.5


def test_grad_norm_uses_megatron_019_getter(monkeypatch):
    from megatron.core.optimizer import clip_grads

    class FakeOptimizer:
        def __init__(self):
            self.grad = torch.ones(4, dtype=torch.float32)

        def get_grads_for_grad_norm(self):
            return [self.grad]

        def get_grad_stats_parallel_group(self):
            return None

    seen = []
    monkeypatch.setattr(
        clip_grads,
        "multi_tensor_applier",
        lambda impl, overflow, tensor_lists, per_parameter: (
            seen.append(tensor_lists) or torch.tensor([3.0]),
            None,
        ),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, op, group: None)

    optimizer = FakeOptimizer()
    assert torch.equal(_get_grad_norm_tensor(optimizer), torch.tensor([3.0]))
    assert seen == [[[optimizer.grad]]]


def test_deferred_reduce_max_takes_megatron_019_group():
    norm = torch.tensor([3.0])

    assert _deferred_passthrough_reduce_max(norm) is norm
    assert _deferred_passthrough_reduce_max(norm, group=object()) is norm
    assert _deferred_passthrough_reduce_max(None, group=None) is None


def _chained_optimizer(skip_threshold=float("inf"), grouped=False, store_param_remainders=False):
    class FakeAdam:
        pass

    class FakeChildOptimizer:
        def __init__(self):
            self.optimizer = FakeAdam()
            self.optimizer.store_param_remainders = store_param_remainders
            self.config = type("Config", (), {"clip_grad": 1.0, "grad_norm_skip_threshold": skip_threshold})()

        def get_parameters(self):
            return [object()]

    class FakeChainedOptimizer:
        def __init__(self):
            self.chained_optimizers = [FakeChildOptimizer()]
            self.config = type("Config", (), {"log_num_zeros_in_grad": False})()

        def prepare_grads(self):
            return False

        def grads_states_parallel_group_is_shared(self):
            return True

        def has_grad_norm_group(self, group):
            return grouped

        def step_with_ready_grads(self):
            return True

    return FakeChainedOptimizer(), FakeAdam


def test_chained_step_rejects_grad_norm_skip_threshold(monkeypatch):
    monkeypatch.setattr(
        "primus.backends.megatron.patches.te_patches.fused_adam_clip_patches._get_grad_norm_tensor",
        lambda optimizer: torch.tensor([3.0]),
    )
    optimizer, adam_type = _chained_optimizer(skip_threshold=10.0)

    with pytest.raises(RuntimeError, match="grad_norm_skip_threshold"):
        _chained_step_with_device_clip(optimizer, adam_type)


def test_chained_step_rejects_separate_grad_norm_group(monkeypatch):
    monkeypatch.setattr(
        "primus.backends.megatron.patches.te_patches.fused_adam_clip_patches._separate_grad_norm_groups",
        lambda: ("mtp",),
    )
    optimizer, adam_type = _chained_optimizer(grouped=True)

    with pytest.raises(RuntimeError, match="separate grad-norm group"):
        _chained_step_with_device_clip(optimizer, adam_type)


def test_chained_step_forwards_device_norm_to_a_param_remainder_adam(monkeypatch):
    norm = torch.tensor([3.0])
    monkeypatch.setattr(
        "primus.backends.megatron.patches.te_patches.fused_adam_clip_patches._get_grad_norm_tensor",
        lambda optimizer: norm,
    )
    monkeypatch.delenv("PRIMUS_FUSED_ADAM_BF16_WRITEBACK", raising=False)
    optimizer, adam_type = _chained_optimizer(store_param_remainders=True)

    assert _chained_step_with_device_clip(optimizer, adam_type) == (True, None, None)
    assert optimizer.chained_optimizers[0].optimizer._primus_clip_norm is norm


def test_metadata_carries_bf16_writeback_address():
    grad = torch.zeros(5, dtype=torch.float32)
    param = torch.zeros(5, dtype=torch.float32)
    exp_avg = torch.zeros(5, dtype=torch.bfloat16)
    exp_avg_sq = torch.zeros(5, dtype=torch.bfloat16)
    model_param = torch.zeros(5, dtype=torch.bfloat16)

    addresses, sizes, block_map, chunk_offsets, chunks, moment_dtype, grad_dtype, remainder = _build_metadata(
        4,
        [[grad], [param], [exp_avg], [exp_avg_sq]],
        {param.data_ptr(): model_param},
    )

    assert addresses.tolist() == [
        grad.data_ptr(),
        param.data_ptr(),
        exp_avg.data_ptr(),
        exp_avg_sq.data_ptr(),
        model_param.data_ptr(),
    ]
    assert sizes.tolist() == [5]
    assert block_map.tolist() == [0, 0]
    assert chunk_offsets.tolist() == [0]
    assert chunks == 2
    assert moment_dtype == 1
    assert grad_dtype == 0
    assert remainder == 0


def test_metadata_carries_param_remainder_address():
    grad = torch.zeros(5, dtype=torch.float32)
    param = torch.zeros(5, dtype=torch.bfloat16)
    exp_avg = torch.zeros(5, dtype=torch.float32)
    exp_avg_sq = torch.zeros(5, dtype=torch.float32)
    remainder = torch.zeros(5, dtype=torch.int16)

    metadata = _build_metadata(
        4, [[grad], [param], [exp_avg], [exp_avg_sq], [remainder]], param_remainders=True
    )

    assert metadata[0].tolist() == [t.data_ptr() for t in (grad, param, exp_avg, exp_avg_sq, remainder)]
    assert metadata[5:] == (0, 0, 1)


@pytest.mark.parametrize("bad", ["fp32_param", "fp32_remainder", "four_lists"])
def test_metadata_rejects_a_malformed_param_remainder_call(bad):
    lists = [
        [torch.zeros(4, dtype=torch.float32)],
        [torch.zeros(4, dtype=torch.float32 if bad == "fp32_param" else torch.bfloat16)],
        [torch.zeros(4, dtype=torch.float32)],
        [torch.zeros(4, dtype=torch.float32)],
        [torch.zeros(4, dtype=torch.float32 if bad == "fp32_remainder" else torch.int16)],
    ]
    if bad == "four_lists":
        lists = lists[:4]

    with pytest.raises(RuntimeError, match="PRIMUS_FUSED_ADAM_CLIP requires"):
        _build_metadata(4, lists, param_remainders=True)


def test_metadata_accepts_direct_bf16_gradient():
    grad = torch.zeros(8, dtype=torch.bfloat16)
    param = torch.zeros(8, dtype=torch.float32)
    exp_avg = torch.zeros(8, dtype=torch.bfloat16)
    exp_avg_sq = torch.zeros(8, dtype=torch.bfloat16)

    *_, moment_dtype, grad_dtype, _ = _build_metadata(8, [[grad], [param], [exp_avg], [exp_avg_sq]])

    assert moment_dtype == 1
    assert grad_dtype == 1


def test_copy_model_grads_attaches_bf16_view_without_cast():
    class Range:
        start = 2
        end = 6
        size = 4

    model_param = torch.zeros(4, dtype=torch.bfloat16)
    model_param.main_grad = torch.arange(8, dtype=torch.bfloat16)
    main_param = torch.zeros(4, dtype=torch.float32)
    optimizer = type(
        "FakeDistributedOptimizer",
        (),
        {
            "is_stub_optimizer": False,
            "ddp_config": type("DDPConfig", (), {"use_megatron_fsdp": False})(),
            "model_float16_groups": [[model_param]],
            "shard_fp32_from_float16_groups": [[main_param]],
            "model_fp32_groups": [],
            "shard_fp32_groups": [],
            "_get_model_param_range_map": lambda self, param: {"param": Range()},
        },
    )()

    _copy_model_grads_to_decoupled(optimizer)

    assert main_param.decoupled_grad.dtype == torch.bfloat16
    assert main_param.decoupled_grad.data_ptr() == model_param.main_grad[2:6].data_ptr()
    assert torch.equal(main_param.decoupled_grad, model_param.main_grad[2:6])


def test_decoupled_grad_norm_filter_uses_transformer_module_helper(monkeypatch):
    from megatron.core import tensor_parallel

    kept = torch.nn.Parameter(torch.zeros(2))
    kept.decoupled_grad = torch.ones(2, dtype=torch.bfloat16)
    shared = torch.nn.Parameter(torch.zeros(2))
    shared.decoupled_grad = torch.ones(2, dtype=torch.bfloat16)
    shared.shared = True
    monkeypatch.setattr(
        tensor_parallel,
        "param_is_not_tensor_parallel_duplicate",
        lambda param, group: True,
    )
    optimizer = type(
        "FakeOptimizer",
        (),
        {"get_parameters": lambda self: [kept, shared], "tp_group": object()},
    )()

    grads = _get_decoupled_grads_for_grad_norm(optimizer)

    assert grads == [kept.decoupled_grad]


def test_static_bf16_unity_scale_requires_bf16_without_grad_scaler():
    static = type(
        "StaticOptimizer",
        (),
        {"config": type("Config", (), {"bf16": True})(), "grad_scaler": None},
    )()
    scaled = type(
        "ScaledOptimizer",
        (),
        {"config": type("Config", (), {"bf16": True})(), "grad_scaler": object()},
    )()
    chained = type("Chained", (), {"chained_optimizers": [static]})()

    assert _uses_static_bf16_unity_scale(static)
    assert _uses_static_bf16_unity_scale(chained)
    assert not _uses_static_bf16_unity_scale(scaled)


def test_prepare_bf16_writeback_maps_master_to_param_buffer(monkeypatch):
    class FakeAdam:
        pass

    class Range:
        start = 2
        end = 6
        size = 4

    main_param = torch.zeros(4, dtype=torch.float32)
    model_param = torch.zeros(4, dtype=torch.bfloat16)
    param_buffer = torch.zeros(8, dtype=torch.bfloat16)
    bucket = type("Bucket", (), {"param_data": param_buffer})()
    buffer = type("Buffer", (), {"buckets": [bucket]})()
    optimizer = type(
        "FakeDistributedOptimizer",
        (),
        {
            "is_stub_optimizer": False,
            "ddp_config": type("DDPConfig", (), {"use_megatron_fsdp": False})(),
            "config": type(
                "Config",
                (),
                {"use_precision_aware_optimizer_no_fp8_or_ds_fp8": False},
            )(),
            "optimizer": FakeAdam(),
            "shard_fp32_from_float16_groups": [[main_param]],
            "model_float16_groups": [[model_param]],
            "model_param_gbuf_map": {model_param: (0, None, 0)},
            "buffers": [buffer],
            "_get_model_param_range_map": lambda self, param: {"gbuf_world_in_bucket": Range()},
        },
    )()
    monkeypatch.setenv("PRIMUS_FUSED_ADAM_BF16_WRITEBACK", "1")

    _prepare_bf16_writeback(optimizer, FakeAdam)

    destination = optimizer.optimizer._primus_bf16_writeback_by_param_ptr[main_param.data_ptr()]
    assert destination.data_ptr() == param_buffer[2:6].data_ptr()
    assert optimizer._primus_bf16_writeback_active


@pytest.mark.parametrize("store_param_remainders", [True, False])
def test_prepare_bf16_writeback_under_the_precision_aware_optimizer(monkeypatch, store_param_remainders):
    """With param remainders the Adam updates the BF16 params themselves: nothing to write back. Without, TE
    holds FP32 masters the writeback cannot reach."""

    class FakeAdam:
        pass

    adam = FakeAdam()
    adam.store_param_remainders = store_param_remainders
    optimizer = type(
        "FakeDistributedOptimizer",
        (),
        {
            "is_stub_optimizer": False,
            "ddp_config": type("DDPConfig", (), {"use_megatron_fsdp": False})(),
            "config": type("Config", (), {"use_precision_aware_optimizer_no_fp8_or_ds_fp8": True})(),
            "optimizer": adam,
        },
    )()
    monkeypatch.setenv("PRIMUS_FUSED_ADAM_BF16_WRITEBACK", "1")

    if store_param_remainders:
        _prepare_bf16_writeback(optimizer, FakeAdam)
        assert not getattr(optimizer, "_primus_bf16_writeback_active", False)
    else:
        with pytest.raises(RuntimeError, match="separate FP32 master"):
            _prepare_bf16_writeback(optimizer, FakeAdam)


def _grad_buffer(factor, params):
    bucket = type("Bucket", (), {"gradient_scaling_factor": factor})()
    return type("Buffer", (), {"gradient_scaling_factor": factor, "buckets": [bucket], "params": params})()


def _model_optimizer(params):
    return type(
        "FakeDistributedOptimizer",
        (),
        {"model_float16_groups": [params], "model_fp32_groups": []},
    )()


def test_defer_expert_grad_scaling_moves_factor_to_params():
    expert = torch.nn.Parameter(torch.zeros(2))
    unscaled = torch.nn.Parameter(torch.zeros(2))
    scaled_buffer = _grad_buffer(0.25, [expert])
    unity_buffer = _grad_buffer(1.0, [unscaled])
    ddp = type("FakeDDP", (), {"expert_parallel_buffers": [scaled_buffer, unity_buffer]})()

    _defer_expert_grad_scaling(ddp)

    assert scaled_buffer.gradient_scaling_factor == 1.0
    assert scaled_buffer.buckets[0].gradient_scaling_factor == 1.0
    assert expert._primus_deferred_grad_scale == 0.25
    assert not hasattr(unscaled, "_primus_deferred_grad_scale")


def test_grad_prescale_reads_deferred_factor(monkeypatch):
    expert = torch.nn.Parameter(torch.zeros(2))
    expert._primus_deferred_grad_scale = 0.25
    dense = torch.nn.Parameter(torch.zeros(2))

    assert _grad_prescale(_model_optimizer([expert])) == 1.0
    monkeypatch.setenv("PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE", "1")
    assert _grad_prescale(_model_optimizer([expert])) == 0.25
    assert _grad_prescale(_model_optimizer([dense])) == 1.0
    with pytest.raises(RuntimeError, match="several deferred gradient scales"):
        _grad_prescale(_model_optimizer([expert, dense]))


def test_grad_norm_weights_deferred_expert_scale(monkeypatch):
    from megatron.core.optimizer import clip_grads

    monkeypatch.setenv("PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE", "1")
    expert = torch.nn.Parameter(torch.zeros(2))
    expert._primus_deferred_grad_scale = 0.25

    class FakeChild:
        def __init__(self, params, grad):
            self.model_float16_groups = [params]
            self.model_fp32_groups = []
            self.grad = grad

        def get_grads_for_grad_norm(self):
            return [self.grad]

    dense_child = FakeChild([torch.nn.Parameter(torch.zeros(2))], torch.tensor([3.0, 0.0]))
    expert_child = FakeChild([expert], torch.tensor([0.0, 16.0]))
    chained = type(
        "FakeChained",
        (),
        {
            "chained_optimizers": [dense_child, expert_child],
            "get_grad_stats_parallel_group": lambda self: None,
        },
    )()
    monkeypatch.setattr(
        clip_grads,
        "multi_tensor_applier",
        lambda impl, overflow, tensor_lists, per_parameter: (
            torch.linalg.vector_norm(torch.cat(tensor_lists[0])).reshape(1),
            None,
        ),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, op, group: None)

    # sqrt(3^2 + (16 / 4)^2)
    assert torch.allclose(_get_grad_norm_tensor(chained), torch.tensor([5.0]))


def test_chained_step_forwards_deferred_scale_to_each_adam(monkeypatch):
    monkeypatch.setenv("PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE", "1")
    monkeypatch.setattr(
        "primus.backends.megatron.patches.te_patches.fused_adam_clip_patches._get_grad_norm_tensor",
        lambda optimizer: torch.tensor([3.0]),
    )
    optimizer, adam_type = _chained_optimizer()
    child = optimizer.chained_optimizers[0]
    expert = torch.nn.Parameter(torch.zeros(2))
    expert._primus_deferred_grad_scale = 0.25
    child.model_float16_groups = [[expert]]
    child.model_fp32_groups = []

    _chained_step_with_device_clip(optimizer, adam_type)

    assert child.optimizer._primus_grad_prescale == 0.25


@pytest.fixture
def deferred_ddp():
    """A model-chunk class whose ``scale_gradients`` is left to Adam (PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE)."""

    class FakeDDP:
        def __init__(self):
            self.scaled, self.zeroed = [], 0

        def scale_gradients(self, scaling_factor):
            self.scaled.append(float(scaling_factor))

        def zero_grad_buffer(self):
            self.zeroed += 1

    _DEFERRED_SCALE.clear()
    _defer_ddp_scale_gradients(FakeDDP)
    yield FakeDDP
    _DEFERRED_SCALE.clear()


def _chunk_optimizer(*chunks):
    child = type("FakeDistributedOptimizer", (), {"model_chunks": list(chunks)})()
    return type("FakeChained", (), {"chained_optimizers": [child]})()


def test_scale_gradients_is_left_to_adam(deferred_ddp):
    ddp = deferred_ddp()

    ddp.scale_gradients(torch.tensor(0.5))

    assert ddp.scaled == []
    assert _take_deferred_scale(_chunk_optimizer(ddp)) == 0.5
    # taken once: the next step starts without a factor
    assert not _DEFERRED_SCALE
    assert _take_deferred_scale(_chunk_optimizer(ddp)) == 1.0
    # two scalings of one step are one factor
    ddp.scale_gradients(0.5)
    ddp.scale_gradients(torch.tensor(0.25))
    assert _take_deferred_scale(_chunk_optimizer(ddp)) == 0.125
    assert ddp.scaled == []


def test_zero_grad_buffer_forgets_the_deferred_scale(deferred_ddp):
    ddp = deferred_ddp()
    ddp.scale_gradients(0.5)

    ddp.zero_grad_buffer()

    assert ddp.zeroed == 1
    assert _take_deferred_scale(_chunk_optimizer(ddp)) == 1.0
    assert ddp.scaled == []


def test_optimizer_zero_grad_forgets_the_deferred_scale(deferred_ddp):
    """A pass that is repeated before the optimizer steps (the rerun state machine) owes its own
    factor only, also when a later patch replaced ``zero_grad_buffer`` (FP8 delayed scaling's
    streamed zeroing replaces it, and with it the forgetting there)."""

    class FakeDistributedOptimizer:
        def __init__(self, *chunks):
            self.model_chunks, self.zeroed = list(chunks), []

        def zero_grad(self, set_to_none=True):
            self.zeroed.append(set_to_none)

    _forget_scale_on_optimizer_zero_grad(FakeDistributedOptimizer)
    deferred_ddp.zero_grad_buffer = lambda self: None  # replaced after the patch: it forgets nothing
    ddp, other = deferred_ddp(), deferred_ddp()
    optimizer = FakeDistributedOptimizer(ddp)
    chained = type("FakeChained", (), {"chained_optimizers": [optimizer]})()
    for _ in range(2):  # the pass and its rerun
        ddp.zero_grad_buffer()
        optimizer.zero_grad(set_to_none=False)
        ddp.scale_gradients(0.5)
    assert optimizer.zeroed == [False, False]
    assert _take_deferred_scale(chained) == 0.5
    # the chunks of another optimizer keep what they owe
    other.scale_gradients(0.25)
    ddp.scale_gradients(0.5)
    optimizer.zero_grad()
    assert [kept[0] for kept in _DEFERRED_SCALE.values()] == [0.25]
    assert ddp.scaled == [] and other.scaled == []


def test_an_optimizer_without_model_chunks_forgets_every_deferred_scale(deferred_ddp):
    """Megatron's non-distributed optimizers do not list their model chunks: the pass one of them
    starts is every chunk's."""

    class FakeFP32Optimizer:
        def zero_grad(self, set_to_none=True):
            return "zeroed"

    _forget_scale_on_optimizer_zero_grad(FakeFP32Optimizer)
    deferred_ddp.zero_grad_buffer = lambda self: None  # replaced after the patch: it forgets nothing
    a, b = deferred_ddp(), deferred_ddp()
    optimizer = FakeFP32Optimizer()
    for _ in range(2):  # the pass and its rerun
        a.zero_grad_buffer()
        b.zero_grad_buffer()
        assert optimizer.zero_grad() == "zeroed"
        a.scale_gradients(0.5)
        b.scale_gradients(0.5)
    assert sorted(kept[0] for kept in _DEFERRED_SCALE.values()) == [0.5, 0.5]
    optimizer.zero_grad()
    assert not _DEFERRED_SCALE
    assert a.scaled == [] and b.scaled == []


def test_every_optimizer_class_settles_and_forgets_the_deferred_scale():
    """The wiring of PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE: each optimizer class under Megatron's base
    that zeroes or prepares gradients itself is patched (the distributed one, those that do not
    list their model chunks, a subclass through the method it inherits); the base and the chained
    optimizer, which asks its children, are left as they are."""

    class FakeDDP:
        def __init__(self):
            self.scaled = []

        def scale_gradients(self, scaling_factor):
            self.scaled.append(float(scaling_factor))

        def zero_grad_buffer(self):
            pass

    class Base:
        def zero_grad(self, set_to_none=True):
            raise NotImplementedError

        def prepare_grads(self):
            raise NotImplementedError

    class Distributed(Base):
        def __init__(self, *chunks):
            self.model_chunks = list(chunks)

        def zero_grad(self, set_to_none=True):
            return "distributed"

        def prepare_grads(self):
            return False

    class Plain(Base):
        def zero_grad(self, set_to_none=True):
            return "plain"

        def prepare_grads(self):
            return False

    class Inheriting(Plain):
        pass

    class Chained(Base):
        def zero_grad(self, set_to_none=True):
            return "chained"

        def prepare_grads(self):
            return "chained"

    untouched = {
        (cls, name): vars(cls)[name] for cls in (Base, Chained) for name in ("zero_grad", "prepare_grads")
    }
    _DEFERRED_SCALE.clear()
    try:
        _install_token_grad_scale(FakeDDP, Base, Chained)
        assert all(vars(cls)[name] is method for (cls, name), method in untouched.items())
        assert "zero_grad" not in vars(Inheriting) and "prepare_grads" not in vars(Inheriting)
        FakeDDP.zero_grad_buffer = lambda self: None  # a later patch replaces it: it forgets nothing
        a, b = FakeDDP(), FakeDDP()
        # scale_gradients is left to Adam
        a.scale_gradients(0.5)
        b.scale_gradients(0.25)
        assert a.scaled == [] and len(_DEFERRED_SCALE) == 2
        # the distributed optimizer's zero_grad forgets its chunks' factors only
        assert Distributed(a).zero_grad() == "distributed"
        assert [kept[0] for kept in _DEFERRED_SCALE.values()] == [0.25]
        # one that does not list its chunks forgets all of them
        a.scale_gradients(0.5)
        assert Inheriting().zero_grad() == "plain"
        assert not _DEFERRED_SCALE
        # prepare_grads outside the chained step scales the buffers by what is owed
        a.scale_gradients(0.5)
        assert Distributed(a).prepare_grads() is False
        assert a.scaled == [0.5] and not _DEFERRED_SCALE
        b.scale_gradients(0.25)
        assert Inheriting().prepare_grads() is False
        assert b.scaled == [0.25] and not _DEFERRED_SCALE
        # the chained optimizer leaves both to its children
        a.scale_gradients(0.5)
        assert Chained().zero_grad() == "chained" and Chained().prepare_grads() == "chained"
        assert len(_DEFERRED_SCALE) == 1 and a.scaled == [0.5]
    finally:
        _DEFERRED_SCALE.clear()


def test_a_collected_chunk_owes_nothing(deferred_ddp):
    ddp = deferred_ddp()
    ddp.scale_gradients(0.5)
    del ddp

    assert _take_deferred_scale(_chunk_optimizer()) == 1.0
    assert not _DEFERRED_SCALE


@pytest.mark.parametrize("case", ["no_chunks", "two_factors", "one_did_not_defer", "another_models_chunk"])
def test_a_scale_adam_cannot_apply_is_settled_on_the_buffers(deferred_ddp, case):
    a, b = deferred_ddp(), deferred_ddp()
    a.scale_gradients(0.5)
    if case == "no_chunks":
        # an optimizer that does not know its model chunks (not Megatron's distributed optimizer)
        optimizer = type("FakeChained", (), {"chained_optimizers": [type("FakeOptimizer", (), {})()]})()
        want = ([0.5], [])
    elif case == "two_factors":
        b.scale_gradients(0.25)
        optimizer, want = _chunk_optimizer(a, b), ([0.5], [0.25])
    elif case == "one_did_not_defer":
        optimizer, want = _chunk_optimizer(a, b), ([0.5], [])
    else:
        b.scale_gradients(0.5)
        optimizer, want = _chunk_optimizer(a), ([0.5], [0.5])

    assert _take_deferred_scale(optimizer) == 1.0

    assert (a.scaled, b.scaled) == want
    assert not _DEFERRED_SCALE


def test_prepare_grads_outside_the_chained_step_scales_the_buffers(deferred_ddp):
    class FakeOptimizer:
        def prepare_grads(self):
            return False

    _settle_scale_before_prepare_grads(FakeOptimizer)
    ddp = deferred_ddp()
    ddp.scale_gradients(0.5)

    assert FakeOptimizer().prepare_grads() is False

    assert ddp.scaled == [0.5]
    assert not _DEFERRED_SCALE
    # nothing owed: the buffers are left alone
    assert FakeOptimizer().prepare_grads() is False
    assert ddp.scaled == [0.5]


def test_chained_step_gives_the_deferred_scale_to_norm_and_adam(deferred_ddp, monkeypatch):
    monkeypatch.setenv("PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE", "1")
    monkeypatch.setattr(
        "primus.backends.megatron.patches.te_patches.fused_adam_clip_patches._get_grad_norm_tensor",
        lambda optimizer: torch.tensor([8.0]),
    )
    optimizer, adam_type = _chained_optimizer()
    child = optimizer.chained_optimizers[0]
    expert = torch.nn.Parameter(torch.zeros(2))
    expert._primus_deferred_grad_scale = 0.5
    child.model_float16_groups = [[expert]]
    child.model_fp32_groups = []
    ddp = deferred_ddp()
    child.model_chunks = [ddp]
    ddp.scale_gradients(torch.tensor(0.25))

    _chained_step_with_device_clip(optimizer, adam_type)

    # the norm of the scaled gradients, and the expert factor times the token factor in the kernel
    assert torch.equal(child.optimizer._primus_clip_norm, torch.tensor([2.0]))
    assert child.optimizer._primus_grad_prescale == 0.125
    assert ddp.scaled == []
    assert not _DEFERRED_SCALE
    # a step without a deferred factor is the step it was
    _chained_step_with_device_clip(optimizer, adam_type)
    assert torch.equal(child.optimizer._primus_clip_norm, torch.tensor([8.0]))
    assert child.optimizer._primus_grad_prescale == 0.5


def test_a_skipped_step_takes_the_deferred_scale_with_it(deferred_ddp, monkeypatch):
    optimizer, adam_type = _chained_optimizer()
    ddp = deferred_ddp()
    optimizer.chained_optimizers[0].model_chunks = [ddp]
    monkeypatch.setattr(type(optimizer), "prepare_grads", lambda self: True)  # an inf / nan gradient
    ddp.scale_gradients(0.5)

    assert _chained_step_with_device_clip(optimizer, adam_type) == (False, None, None)

    assert ddp.scaled == []
    assert not _DEFERRED_SCALE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kernel_grad_prescale_matches_prescaled_grad():
    extension = _load_extension()
    torch.manual_seed(0)
    n = 4099
    grad = torch.randn(n, device="cuda")
    param = torch.randn(n, device="cuda")
    exp_avg = torch.randn(n, device="cuda").abs() * 1e-3
    exp_avg_sq = torch.randn(n, device="cuda").abs() * 1e-6
    norm = torch.tensor([2.0], device="cuda")

    def step(g, prescale):
        tensors = [g.clone(), param.clone(), exp_avg.clone(), exp_avg_sq.clone()]
        metadata = _build_metadata(1024, [[t] for t in tensors])
        extension.fused_adam_clip(
            *metadata[:5], 1024, 1e-3, 0.9, 0.95, 1e-8, 3, 1, 1, 0.1, *metadata[5:], norm, 1.0, prescale
        )
        return tensors[1:]

    for got, want in zip(step(grad, 0.25), step(grad * 0.25, 1.0)):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)


_ADAM = dict(lr=3e-4, beta1=0.9, beta2=0.95, eps=1e-8, step=7, mode=1, bias_correction=1, weight_decay=0.1)


def _four_list_state(sizes, seed):
    """BF16 grads and moments with FP32 params (TE's four-list path) for tensors of ``sizes``."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    lists = [[], [], [], []]
    for n in sizes:
        lists[0].append((1e-3 * torch.randn(n, generator=g)).to("cuda", torch.bfloat16))
        lists[1].append((0.02 * torch.randn(n, generator=g)).cuda())
        lists[2].append((1e-4 * torch.randn(n, generator=g)).to("cuda", torch.bfloat16))
        lists[3].append((1e-8 * torch.rand(n, generator=g)).to("cuda", torch.bfloat16))
    return lists


def _te_step(lists):
    # transformer_engine_torch is importable only once transformer_engine.pytorch has loaded it
    pytest.importorskip("transformer_engine.pytorch")
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.optimizers import multi_tensor_applier

    noop = torch.zeros(1, dtype=torch.int, device="cuda")
    a = _ADAM
    multi_tensor_applier(
        tex.multi_tensor_adam, noop, lists, a["lr"], a["beta1"], a["beta2"], a["eps"], a["step"], a["mode"],
        a["bias_correction"], a["weight_decay"],
    )  # fmt: skip


def _fused_step(lists, grad_norm, max_norm=1.0, chunk_size=2048 * 32):
    metadata = _build_metadata(chunk_size, lists)
    a = _ADAM
    _load_extension().fused_adam_clip(
        *metadata[:5], chunk_size, a["lr"], a["beta1"], a["beta2"], a["eps"], a["step"], a["mode"],
        a["bias_correction"], a["weight_decay"], *metadata[5:],
        torch.tensor([grad_norm], dtype=torch.float32, device="cuda"), max_norm, 1.0,
    )  # fmt: skip


def _clone(lists):
    return [[t.clone() for t in tensors] for tensors in lists]


def _assert_same_bits(ref, got):
    for name, r, g in zip(("grad", "param", "exp_avg", "exp_avg_sq"), ref, got):
        for i, (a, b) in enumerate(zip(r, g)):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"{name}[{i}] differs"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kernel_matches_te_without_clipping():
    """A norm below max_norm: coefficient 1, so every output must equal TE's ``multi_tensor_adam`` bit for bit;
    sizes cover the 8-wide vector path, its tail and a tensor over one chunk."""
    ref = _four_list_state([8, 13, 4096 + 5, 2048 * 32 + 24], seed=0)
    got = _clone(ref)
    _te_step(ref)
    _fused_step(got, grad_norm=0.5)
    _assert_same_bits(ref, got)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_kernel_matches_te_on_misaligned_shards():
    """Distributed-optimizer shards are views at any element offset of a flat buffer: views 1 and 3 elements in
    (2 and 6 bytes past a 16-byte boundary for BF16, 4 and 12 for FP32) must still match TE's
    ``multi_tensor_adam`` bit for bit."""
    sizes = [4096 + 7, 2048 * 32 + 3]
    full = _four_list_state([n + 3 for n in sizes], seed=2)
    ref = _clone(full)
    got = _clone(full)

    def views(lists, offset):
        return [[t[offset : offset + n] for t, n in zip(tensors, sizes)] for tensors in lists]

    for offset in (1, 3):
        ref_v, got_v = views(ref, offset), views(got, offset)
        assert all(t.data_ptr() % 16 for tensors in got_v for t in tensors)
        _te_step(ref_v)
        _fused_step(got_v, grad_norm=0.5)
    _assert_same_bits(ref, got)


def _remainder_state(sizes, seed):
    """FP32 grads and moments with BF16 params + int16 remainders (TE's five-list remainder path): FP32 masters
    split as TE stores them, every remainder pattern (the tie 0x8000 and the sign bit's both sides) included.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    lists = [[], [], [], [], []]
    for n in sizes:
        master = (0.02 * torch.randn(n, generator=g)).view(torch.int32)
        low = torch.randint(0, 1 << 16, (n,), generator=g, dtype=torch.int32)
        low[: min(n, 4)] = torch.tensor([0, 0x7FFF, 0x8000, 0xFFFF], dtype=torch.int32)[: min(n, 4)]
        master = (master & ~0xFFFF) | low
        param, remainder = _split_master(master.view(torch.float32))
        lists[0].append((1e-3 * torch.randn(n, generator=g)).cuda())
        lists[1].append(param.cuda())
        lists[2].append((1e-4 * torch.randn(n, generator=g)).cuda())
        lists[3].append((1e-8 * torch.rand(n, generator=g)).cuda())
        lists[4].append(remainder.cuda())
    return lists


def _split_master(master):
    bits = master.view(torch.int32).long() & 0xFFFFFFFF
    low = bits & 0xFFFF
    high = ((bits >> 16) + (low >= 0x8000).long()) & 0xFFFF
    as_int16 = lambda x: torch.where(x >= 0x8000, x - 0x10000, x).to(torch.int16)
    return as_int16(high).view(torch.bfloat16), as_int16(low)


def _join_master(param, remainder):
    high = param.view(torch.int16).long() & 0xFFFF
    low = remainder.long() & 0xFFFF
    high = (high - (low >= 0x8000).long()) & 0xFFFF
    bits = (high << 16) | low
    return torch.where(bits >= 1 << 31, bits - (1 << 32), bits).to(torch.int32).view(torch.float32)


def _te_remainder_step(lists):
    pytest.importorskip("transformer_engine.pytorch")
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.optimizers import multi_tensor_applier

    noop = torch.zeros(1, dtype=torch.int, device="cuda")
    a = _ADAM
    multi_tensor_applier(
        tex.multi_tensor_adam_param_remainder, noop, lists, a["lr"], a["beta1"], a["beta2"], a["eps"], a["step"],
        a["mode"], a["bias_correction"], a["weight_decay"],
    )  # fmt: skip


def _fused_remainder_step(lists, grad_norm, max_norm=1.0, chunk_size=2048 * 32):
    metadata = _build_metadata(chunk_size, lists, param_remainders=True)
    a = _ADAM
    _load_extension().fused_adam_clip(
        *metadata[:5], chunk_size, a["lr"], a["beta1"], a["beta2"], a["eps"], a["step"], a["mode"],
        a["bias_correction"], a["weight_decay"], *metadata[5:],
        torch.tensor([grad_norm], dtype=torch.float32, device="cuda"), max_norm, 1.0,
    )  # fmt: skip


def _assert_same_remainder_bits(ref, got):
    for name, r, g in zip(("grad", "param", "exp_avg", "exp_avg_sq", "remainder"), ref, got):
        for i, (a, b) in enumerate(zip(r, g)):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), f"{name}[{i}] differs"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_param_remainder_split_matches_te_encoding():
    """The host split / join used by these tests is TE's: a TE step with lr 0 and no weight decay leaves every
    master as it was and stores it again as this split does (ties included)."""
    pytest.importorskip("transformer_engine.pytorch")
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.optimizers import multi_tensor_applier

    ref = _remainder_state([4096 + 5], seed=4)
    got = _clone(ref)
    noop = torch.zeros(1, dtype=torch.int, device="cuda")
    multi_tensor_applier(tex.multi_tensor_adam_param_remainder, noop, got, 0.0, 0.9, 0.95, 1e-8, 7, 1, 1, 0.0)
    assert torch.equal(got[1][0].view(torch.int16), ref[1][0].view(torch.int16))
    assert torch.equal(got[4][0], ref[4][0])
    master = _join_master(ref[1][0], ref[4][0])
    assert torch.equal(master.view(torch.int32), _join_master(*_split_master(master)).view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_param_remainder_kernel_matches_te_without_clipping():
    """A norm below max_norm: TE's ``multi_tensor_adam_param_remainder`` step. With FP32 gradients and moments the
    FP32-master kernel's fused multiply-adds differ from TE's in the last bit (TE's remainder kernel is bitwise its
    FP32 one), so the update is compared to rounding and the encoding of the result exactly."""
    sizes = [8, 13, 4096 + 5, 2048 * 32 + 24]
    ref = _remainder_state(sizes, seed=0)
    got = _clone(ref)
    _te_remainder_step(ref)
    _fused_remainder_step(got, grad_norm=0.5)
    for i in range(len(sizes)):
        master = _join_master(got[1][i], got[4][i])
        torch.testing.assert_close(master, _join_master(ref[1][i], ref[4][i]), rtol=1e-6, atol=1e-8)
        param, remainder = _split_master(master)
        assert torch.equal(got[1][i].view(torch.int16), param.view(torch.int16))
        assert torch.equal(got[4][i], remainder)
        for index in (2, 3):
            torch.testing.assert_close(got[index][i], ref[index][i], rtol=1e-5, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("grad_norm", [0.5, 4.0])
@pytest.mark.parametrize("offset", [0, 1, 3])
def test_param_remainder_master_matches_the_fp32_master_kernel(grad_norm, offset):
    """The master rebuilt from the BF16 param and remainder after a step is the FP32-master kernel's master bit
    for bit, with and without clipping, aligned and on views 1 and 3 elements into a buffer (the per-element
    path), and the BF16 param is that master rounded as TE rounds it."""
    sizes = [13, 4096 + 5, 2048 * 32 + 24]
    remainder_lists = _remainder_state([n + offset for n in sizes], seed=3)
    fp32_lists = [
        remainder_lists[0],
        [_join_master(p, r) for p, r in zip(remainder_lists[1], remainder_lists[4])],
        remainder_lists[2],
        remainder_lists[3],
    ]
    views = lambda lists: [[t[offset : offset + n] for t, n in zip(ts, sizes)] for ts in lists]
    fp32_lists = views(_clone(fp32_lists))
    remainder_lists = views(_clone(remainder_lists))
    _fused_step(fp32_lists, grad_norm=grad_norm)
    _fused_remainder_step(remainder_lists, grad_norm=grad_norm)

    for i, master in enumerate(fp32_lists[1]):
        rebuilt = _join_master(remainder_lists[1][i], remainder_lists[4][i])
        assert torch.equal(rebuilt.view(torch.int32), master.view(torch.int32)), f"master[{i}] differs"
        param, remainder = _split_master(master)
        assert torch.equal(remainder_lists[1][i].view(torch.int16), param.view(torch.int16))
        assert torch.equal(remainder_lists[4][i], remainder)
    for name, index in (("exp_avg", 2), ("exp_avg_sq", 3)):
        for i, (a, b) in enumerate(zip(fp32_lists[index], remainder_lists[index])):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32)), f"{name}[{i}] differs"
