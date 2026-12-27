###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``combined_1f1b_head_prefix_layers`` / ``combined_1f1b_tail_defer_wgrad`` against today's schedule.

One GPU: a small MoE GPTModel (alltoall dispatcher, EP1) in Megatron DDP with overlapped grad reduce,
run through today's ``combined_1f1b_schedule_for_no_pipelining`` and through the edges schedule on
the same weights and micro-batches. The loss of every micro-batch and every parameter's
``main_grad`` must be equal bit for bit, and DDP's grad-ready hooks must count each parameter
once, with its final ``main_grad`` (after the last micro-batch's wgrad). With ``delay_wgrad_compute``
the held wgrads are Megatron's expert ``backward_dw``.
"""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

NUM_LAYERS = 4
SEQ = 64
MBS = 2
VOCAB = 128


@pytest.fixture(scope="module")
def single_rank(tmp_path_factory):
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    env = pytest.MonkeyPatch()
    env.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    # The model asks for the unfused attention backend, and Megatron sets these three for it; an
    # image that bakes NVTE_FUSED_ATTN=1 would otherwise fail its check. Restored afterwards.
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        env.delenv(name, raising=False)
    torch.cuda.set_device(0)
    created = not dist.is_initialized()
    if created:
        store = dist.FileStore(str(tmp_path_factory.mktemp("c1f1b_edges") / "store"), 1)
        dist.init_process_group(backend="nccl", store=store, world_size=1, rank=0)
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(1, 1, expert_model_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()
        if created:
            dist.destroy_process_group()
        env.undo()


def _keep_inputs(monkeypatch):
    """At EP1 the alltoall dispatch returns its input's storage, which the nodes' free_input then
    frees (today's schedule fails the same way). Keep node inputs, for this test only: memory only,
    no values change."""
    from megatron.core.models.common.utils import TransformerLayerNode

    monkeypatch.setattr(TransformerLayerNode, "_resolve_free_input", staticmethod(lambda *args: False))


def _build(delay_wgrad, monkeypatch):
    _keep_inputs(monkeypatch)
    from megatron.core.distributed import (
        DistributedDataParallel,
        DistributedDataParallelConfig,
    )
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.module import Float16Module
    from megatron.core.transformer.transformer_config import TransformerConfig

    config = TransformerConfig(
        num_layers=NUM_LAYERS,
        hidden_size=256,
        ffn_hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_ffn_hidden_size=256,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_router_load_balancing_type="none",
        moe_router_dtype="fp32",
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_backend=AttnBackend.unfused,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        deterministic_mode=True,
        gradient_accumulation_fusion=False,
    )
    # Megatron allows combined 1F1B only with EP > 1; on one GPU the flags are set after the checks.
    config.overlap_moe_expert_parallel_comm = True
    config.delay_wgrad_compute = delay_wgrad
    spec = get_gpt_decoder_block_spec(config=config, use_transformer_engine=True)
    torch.manual_seed(1)
    gpt = GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=VOCAB,
        max_sequence_length=SEQ,
        pre_process=True,
        post_process=True,
    ).cuda()
    gpt = Float16Module(config, gpt)  # as training wraps it: parameters in BF16
    ddp_config = DistributedDataParallelConfig(
        overlap_grad_reduce=True, grad_reduce_in_fp32=True, delay_wgrad_compute=delay_wgrad
    )
    model = DistributedDataParallel(config=config, ddp_config=ddp_config, module=gpt)
    return model, config


def _data(n):
    g = torch.Generator(device="cuda").manual_seed(5)
    out = []
    for _ in range(n):
        ids = torch.randint(0, VOCAB, (MBS, SEQ), device="cuda", generator=g)
        out.append(
            dict(
                input_ids=ids,
                labels=torch.roll(ids, -1, 1),
                position_ids=torch.arange(SEQ, device="cuda").repeat(MBS, 1),
                attention_mask=None,
            )
        )
    return out


def _loss_func(output_tensor):
    loss = output_tensor.float().sum()
    return loss, {"lm loss": loss.detach().clone()}


def _forward_step(data_iterator, model, return_schedule_plan=False):
    assert return_schedule_plan
    return model.build_schedule_plan(**next(data_iterator)), _loss_func


class _GradReady:
    """Records, per parameter, the counted (is_last_microbatch) grad-ready calls and main_grad then."""

    def __init__(self, monkeypatch):
        from megatron.core.distributed.param_and_grad_buffer import (
            _ParamAndGradBucketGroup,
        )

        self.counted = {}
        original = _ParamAndGradBucketGroup.register_grad_ready

        def register_grad_ready(group, param, *args, **kwargs):
            if group.is_last_microbatch:
                self.counted.setdefault(param, []).append(param.main_grad.clone())
            return original(group, param, *args, **kwargs)

        monkeypatch.setattr(_ParamAndGradBucketGroup, "register_grad_ready", register_grad_ready)


def _step(model, config, schedule, n, init, recorder=None):
    with torch.no_grad():
        for p, v in zip(model.parameters(), init):
            p.copy_(v)
    model.zero_grad_buffer()
    if recorder is not None:
        recorder.counted.clear()
    store = []
    schedule(
        _forward_step,
        iter(_data(n)),
        model,
        n,
        None,
        None,
        store,
        config,
        False,
        None,
        False,
        model.no_sync,
        torch.zeros([], dtype=torch.int, device="cuda"),
        lambda x: x,
    )
    model.finish_grad_sync()
    torch.cuda.synchronize()
    losses = [s["lm loss"] for s in store]
    grads = {name: p.main_grad.clone() for name, p in model.module.module.named_parameters()}
    return losses, grads


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)  # 1-D: a 0-dim loss cannot change element size


def _assert_same(ref, new, label):
    for i, (a, b) in enumerate(zip(ref[0], new[0])):
        assert torch.equal(_bits(a), _bits(b)), f"{label}: loss of micro-batch {i} differs"
    assert len(ref[0]) == len(new[0])
    for name, a in ref[1].items():
        assert torch.equal(_bits(a), _bits(new[1][name])), f"{label}: main_grad of {name} differs"


@pytest.mark.parametrize("delay_wgrad", [False, True])
def test_edges_bitwise(single_rank, monkeypatch, delay_wgrad):
    from megatron.core.pipeline_parallel.combined_1f1b import (
        combined_1f1b_schedule_for_no_pipelining as today,
    )

    from primus.backends.megatron.core.pipeline_parallel.combined_1f1b_edges import (
        combined_1f1b_edges_schedule as edges,
    )

    model, config = _build(delay_wgrad, monkeypatch)
    init = [p.detach().clone() for p in model.parameters()]
    n = 4
    _step(model, config, today, n, init)  # the first batch only learns DDP's grad-ready counts
    recorder = _GradReady(monkeypatch)
    ref = _step(model, config, today, n, init, recorder)
    _assert_same(ref, _step(model, config, today, n, init), "today vs today")
    assert any(g.abs().sum() > 0 for g in ref[1].values())

    variants = [
        dict(head_layers=0, tail_layers=0),
        dict(head_layers=1, tail_layers=0),
        dict(head_layers=NUM_LAYERS - 1, tail_layers=0),
        dict(head_layers=0, tail_layers=None),
        dict(head_layers=0, tail_layers=1),
        dict(head_layers=2, tail_layers=None),
    ]
    params = dict(model.module.module.named_parameters())
    for kwargs in variants:
        label = f"{kwargs} delay_wgrad={delay_wgrad}"
        new = _step(model, config, partial(edges, **kwargs), n, init, recorder)
        _assert_same(ref, new, label)
        for name, p in params.items():
            calls = recorder.counted.get(p, [])
            assert len(calls) == 1, f"{label}: {name} counted {len(calls)} times"
            assert torch.equal(
                _bits(calls[0]), _bits(new[1][name])
            ), f"{label}: {name} was counted before its last wgrad"
    # Two micro-batches: the head and the tail meet in the one pair.
    ref2 = _step(model, config, today, 2, init)
    _assert_same(ref2, _step(model, config, partial(edges, head_layers=2, tail_layers=None), 2, init), "n=2")


def test_tail_holds_and_runs_in_last_backward(single_rank, monkeypatch):
    """With the tail on, the held mlp wgrads of mb N-2 run inside B(N-1), each before that
    layer's mlp backward, under no_sync."""
    from megatron.core.models.common.utils import TransformerLayerNode

    from primus.backends.megatron.core.pipeline_parallel import (
        combined_1f1b_edges as mod,
    )

    model, config = _build(True, monkeypatch)
    init = [p.detach().clone() for p in model.parameters()]
    events = []
    orig_bw, orig_dw = TransformerLayerNode.backward, TransformerLayerNode.backward_dw

    def backward(self, *grad):
        if self.name == "mlp":
            events.append(("bwd", id(self)))
        return orig_bw(self, *grad)

    def backward_dw(self):
        if self.name == "mlp":
            in_sync = all(
                g.is_last_microbatch for g in model.bucket_groups + model.expert_parallel_bucket_groups
            )
            events.append(("dw", id(self), in_sync))
        return orig_dw(self)

    monkeypatch.setattr(TransformerLayerNode, "backward", backward)
    monkeypatch.setattr(TransformerLayerNode, "backward_dw", backward_dw)
    n = 3
    _step(model, config, partial(mod.combined_1f1b_edges_schedule, head_layers=1, tail_layers=None), n, init)
    bwd = [i for i, e in enumerate(events) if e[0] == "bwd"]
    dw = [e for e in events if e[0] == "dw"]
    assert len(bwd) == n * NUM_LAYERS and len(dw) == n * NUM_LAYERS
    # B(N-1) (its mlp backwards are the last NUM_LAYERS): each layer's held wgrad of mb N-2 runs
    # right before that layer's mlp backward, inside no_sync; B(N-1)'s own wgrads run in sync.
    for i in bwd[-NUM_LAYERS:]:
        assert events[i - 1][0] == "dw" and events[i - 1][2] is False, events[i - 1]
        assert events[i + 1][0] == "dw" and events[i + 1][2] is True, events[i + 1]
    # Before B(N-1), every mlp backward is followed by its own wgrad except mb N-2's.
    assert sum(1 for e in events[: bwd[-NUM_LAYERS]] if e[0] == "dw") == (n - 1) * NUM_LAYERS - NUM_LAYERS + 1


def test_validate():
    from primus.backends.megatron.patches.parallelism.combined_1f1b_edges_patches import (
        tail_layers,
        validate_combined_1f1b_edges,
    )

    base = dict(
        num_layers=36,
        overlap_moe_expert_parallel_comm=True,
        pipeline_model_parallel_size=1,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        turbo_fused_grouped_gemm_delay_wgrad=True,
    )
    validate_combined_1f1b_edges(SimpleNamespace(**base, combined_1f1b_head_prefix_layers=0))
    validate_combined_1f1b_edges(
        SimpleNamespace(**base, combined_1f1b_head_prefix_layers=14, combined_1f1b_tail_defer_wgrad=True)
    )
    validate_combined_1f1b_edges(  # the operating point's graphs: local, attention only
        SimpleNamespace(
            **base, combined_1f1b_head_prefix_layers=6, cuda_graph_impl="local", cuda_graph_modules=["attn"]
        )
    )
    for bad in (
        dict(combined_1f1b_head_prefix_layers=36),
        dict(combined_1f1b_head_prefix_layers=4, pipeline_model_parallel_size=2),
        dict(combined_1f1b_head_prefix_layers=4, overlap_moe_expert_parallel_comm=False),
        dict(combined_1f1b_head_prefix_layers=4, hidden_dropout=0.1),
        dict(combined_1f1b_tail_defer_wgrad=True, turbo_fused_grouped_gemm_delay_wgrad=False),
        dict(combined_1f1b_head_prefix_layers=4, use_megatron_fsdp=True),
        dict(combined_1f1b_head_prefix_layers=4, cuda_graph_impl="transformer_engine"),
        dict(combined_1f1b_head_prefix_layers=4, cuda_graph_impl="local", cuda_graph_modules=["attn", "moe"]),
        dict(combined_1f1b_head_prefix_layers=4, cuda_graph_impl="local", cuda_graph_modules=[]),
    ):
        with pytest.raises(ValueError):
            validate_combined_1f1b_edges(SimpleNamespace(**{**base, **bad}))
    assert tail_layers(True) is None and tail_layers(False) == 0 and tail_layers(3) == 3
