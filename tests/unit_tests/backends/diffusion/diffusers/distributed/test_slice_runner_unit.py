###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The slice runner without a pipeline: the ``primus_diffusion_pp.virtual`` section (validation, the stubs that refuse), torch's
action lists for the layouts the slice plays, the synthetic neighbours, the recording file, and one slice on a world of one process
(gloo, default group)."""

import re
import socket
import types
import weakref

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_runner as sr,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)

BASE = dict(pp=4, V=2, rank=1, microbatches=8)


def _cfg(**kw):
    return sr.SliceConfig.from_mapping(dict(BASE, **kw))


# ------------------------------------------------------------------------------------------------ the YAML section


def test_the_section_is_declared_and_read_from_the_options():
    options.load({"primus_diffusion_pp": {"virtual": dict(BASE, schedule="zbv", neighbours="synthetic")}})
    assert "primus_diffusion_pp.virtual" not in options.undeclared() and options.undeclared() == []
    cfg = sr.SliceConfig.from_options()
    assert (cfg.pp, cfg.V, cfg.rank, cfg.schedule, cfg.microbatches) == (4, 2, 1, "zbv", 8)
    assert (cfg.neighbours, cfg.timing, cfg.dp_replicas) == ("synthetic", "free", 1)
    assert cfg.stage_ids() == [1, 6] and cfg.n_stages == 8
    options.load({})
    assert sr.SliceConfig.from_options() is None


def test_interleaved_places_chunk_c_at_stage_c_times_pp_plus_rank():
    assert _cfg(rank=3).stage_ids() == [3, 7]


@pytest.mark.parametrize(
    "bad,match",
    [
        (dict(pp=1), "pp must be >= 2"),
        (dict(rank=4), r"rank must be in \[0, pp 4\)"),
        (dict(V=0), "V must be >= 1"),
        (dict(microbatches=0), "microbatches must be >= 1"),
        (dict(pp=True), "pp must be an integer"),
        (dict(schedule="gpipe"), "schedule must be one of"),
        (dict(schedule="zbv", V=3), "exactly 2 chunks"),
        (dict(neighbours="peer"), "neighbours must be one of"),
        (dict(neighbours={"mode": "synthetic", "path": "x"}), "only for mode replay"),
        (dict(neighbours={"mode": "replay", "path": "x", "extra": 1}), "takes mode and path"),
        (dict(timing="sim"), "timing must be one of"),
        (dict(dp_replicas=0), "dp_replicas must be >= 1"),
        (dict(dp_replicas="2"), "dp_replicas must be an integer"),
        (dict(colour="red"), "unknown keys"),
    ],
)
def test_the_section_refuses_a_bad_value_with_the_key_in_the_message(bad, match):
    with pytest.raises(ValueError, match=match):
        _cfg(**bad)


def test_the_required_keys_are_named():
    with pytest.raises(ValueError, match=r"needs \['rank', 'microbatches'\]"):
        sr.SliceConfig.from_mapping(dict(pp=4, V=2))
    with pytest.raises(ValueError, match="must be a mapping"):
        sr.SliceConfig.from_mapping("synthetic")


@requires_torch_pipelining
def test_dp_replicas_is_a_validated_key_and_the_replicate_group_is_only_for_more_than_one():
    assert _cfg().dp_replicas == 1 and _cfg(dp_replicas=4).dp_replicas == 4
    with pytest.raises(ValueError, match="replicate_group= is for dp_replicas > 1"):
        sr.SliceRunner(_cfg(), torch.nn.Module(), replicate_group=object())


def test_the_replicate_buffers_need_an_fsdp2_chunk_and_a_process_group():
    with pytest.raises(ValueError, match="every chunk must be an FSDP2 root"):
        sr.replicate_payload([torch.nn.Linear(2, 2)])
    with pytest.raises(ValueError, match="dp_replicas >= 2"):
        sr.ReplicateBuffers(1)
    with pytest.raises(ValueError, match="initialise torch.distributed"):
        sr.ReplicateBuffers(2)


def _fake_group(reduce_dtype, param_dtype, orig_dtype, grad_dtype, numels=(6, 2), grad=True):
    """An FSDP2 parameter group as ``replicate_payload`` reads it: the policy's reduce dtype, each parameter's gather and own dtype, its
    padded shard size and its sharded gradient."""
    params = [
        types.SimpleNamespace(
            param_dtype=param_dtype,
            orig_dtype=orig_dtype,
            padded_sharded_param_size=torch.Size([n]),
            sharded_param=types.SimpleNamespace(grad=torch.zeros(n, dtype=grad_dtype) if grad else None),
        )
        for n in numels
    ]
    return types.SimpleNamespace(_reduce_dtype=reduce_dtype, fsdp_params=params)


@pytest.mark.parametrize(
    "reduce,param,orig,grad,want",
    [
        (
            torch.float32,
            None,
            torch.float32,
            torch.float32,
            torch.float32,
        ),  # the default: float32 masters, float32 reduce
        (
            torch.float32,
            torch.bfloat16,
            torch.float32,
            torch.float32,
            torch.float32,
        ),  # bf16 gather, float32 reduce
        (None, None, torch.bfloat16, torch.bfloat16, torch.bfloat16),  # no policy: the parameter's own dtype
        (
            None,
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            torch.bfloat16,
        ),  # no reduce dtype: the gather's (compute) dtype, not the masters'
    ],
)
def test_the_replicate_buffer_dtype_is_the_reduce_dtype_then_the_gather_dtype_then_the_parameters_own(
    reduce, param, orig, grad, want
):
    entry = sr._group_entry("stage0.root", _fake_group(reduce, param, orig, grad))
    assert entry == ("stage0.root", 8, want)


@pytest.mark.parametrize(
    "reduce,param,orig,grad",
    [
        (torch.bfloat16, None, torch.float32, torch.float32),  # reduce_dtype: bfloat16 with float32 masters
        (
            None,
            torch.bfloat16,
            torch.float32,
            torch.float32,
        ),  # reduces in the gather's dtype, the gradient is float32
        (torch.float32, None, torch.bfloat16, torch.bfloat16),
    ],
)
def test_a_group_that_reduces_in_another_dtype_than_its_gradient_is_refused(reduce, param, orig, grad):
    """Real HSDP then holds the reduce-dtype output until the backward ends, which the slice does not hold: refused, not under-reported."""
    with pytest.raises(
        ValueError, match=r"reduces in torch\.\w+ but its gradient is torch\.\w+.*holds no such buffer"
    ):
        sr._group_entry("stage1.blocks.0", _fake_group(reduce, param, orig, grad))


def test_a_group_without_a_gradient_has_no_replicate_buffer():
    assert (
        sr._group_entry(
            "stage0.root", _fake_group(torch.float32, None, torch.float32, torch.float32, grad=False)
        )
        is None
    )


def _fake_chunk(stage, trainable=True):
    return types.SimpleNamespace(
        stage=stage, parameters=lambda: iter([torch.nn.Parameter(torch.zeros(1), trainable)])
    )


def test_a_chunk_that_ran_a_backward_and_got_no_gradient_is_refused_with_its_stage():
    with pytest.raises(
        ValueError,
        match=r"stage 3 has trainable parameters and ran a backward in this step, but none of its FSDP2",
    ):
        sr._refuse_chunk_without_gradient(_fake_chunk(3), 0, {0, 3})
    # not refused: a gradient arrived, the stage ran no backward (or the step has not run), or it has nothing to train
    sr._refuse_chunk_without_gradient(_fake_chunk(3), 2, {0, 3})
    sr._refuse_chunk_without_gradient(_fake_chunk(3), 0, {0})
    sr._refuse_chunk_without_gradient(_fake_chunk(3), 0, None)
    sr._refuse_chunk_without_gradient(_fake_chunk(3, trainable=False), 0, {3})


def _live_bytes():
    """The bytes of the distinct CPU storages that live tensors hold (the CPU has no allocator count like ``torch.cuda.memory_allocated``)."""
    import gc

    gc.collect()
    storages = {}
    for obj in gc.get_objects():
        if issubclass(type(obj), torch.Tensor) and not obj.is_meta:
            try:
                storage = obj.untyped_storage()
                if storage.nbytes():
                    storages[storage.data_ptr()] = storage.nbytes()
            except Exception:  # a wrapper subclass has no storage of its own; a freed one is invalid
                continue
    return sum(storages.values())


def test_the_replicate_all_reduce_works_through_one_scratch_that_is_freed_and_holds_nothing(
    world_of_one, monkeypatch
):
    calls, views = [], []
    original = dist.all_reduce

    def spy(tensor, *args, **kwargs):
        calls.append((tensor.numel(), tensor.dtype, tensor.untyped_storage().data_ptr()))
        views.append(weakref.ref(tensor))
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(dist, "all_reduce", spy)
    buffers = sr.ReplicateBuffers(4)
    payload = [
        ("a", 10, torch.float32),
        ("b", 3, torch.bfloat16),
        ("empty", 0, torch.float32),
        ("c", 7, torch.float32),
    ]
    live = _live_bytes()
    out = buffers.reduce(payload)
    assert [(n, d) for n, d, _ in calls] == [
        (10, torch.float32),
        (3, torch.bfloat16),
        (7, torch.float32),
    ]  # one all-reduce per buffer
    assert len({ptr for _, _, ptr in calls}) == 1  # all through the same scratch
    assert (out["replicas"], out["groups"], out["ops"], out["bytes"]) == (4, 3, 3, 40 + 6 + 28)
    assert (out["scratch_bytes"], out["resident_bytes"]) == (
        40,
        0,
    )  # the largest buffer, and nothing left allocated
    assert buffers.moved == {"ops": 3, "bytes": 74}
    assert all(ref() is None for ref in views)  # the views are gone
    assert _live_bytes() == live  # and the scratch: no tensor of the call is alive
    assert not [v for v in vars(buffers).values() if isinstance(v, (torch.Tensor, list))]
    assert buffers.reduce([])["bytes"] == 0 and buffers.moved["bytes"] == 74


def test_cp_is_a_validated_key_with_default_one():
    assert _cfg().cp == 1 and _cfg(cp=4).cp == 4
    with pytest.raises(ValueError, match="cp must be >= 1"):
        _cfg(cp=0)


# ------------------------------------------------------------------------------------------------ stubs that refuse


@requires_torch_pipelining
def test_neighbours_traffic_needs_the_pairs_group_and_only_traffic_takes_one():
    with pytest.raises(ValueError, match="needs traffic_group="):
        sr.SliceRunner(_cfg(neighbours="traffic"), torch.nn.Module())
    with pytest.raises(ValueError, match="is for neighbours: traffic"):
        sr.SliceRunner(_cfg(), torch.nn.Module(), traffic_group=object())
    with pytest.raises(ValueError, match="needs the pair's process group"):
        sr.TrafficNeighbours([((2, 3), torch.float32)])


# ------------------------------------------------------------------------------------------------ torch's pipelining members


@requires_torch_pipelining
def test_the_torch_in_use_has_every_pipelining_member_the_runner_calls():
    sr.require_torch_pipelining()


def test_a_missing_or_reshaped_pipelining_member_is_refused_by_name(monkeypatch):
    from torch.distributed.pipelining import PipelineStage, schedules

    monkeypatch.setattr(PipelineStage, "_retrieve_recv_grads", None, raising=False)
    monkeypatch.setattr(PipelineStage, "forward_one_chunk", lambda self, chunk, args, kwargs=None: None)
    monkeypatch.setattr(schedules, "_add_reduce_grad", lambda actions, n: actions)
    kinds = {name: name for name in sr._COMPUTATION_TYPES if name != "WAIT_REDUCE_GRAD"}
    monkeypatch.setattr(schedules, "_ComputationType", types.SimpleNamespace(**kinds))
    with pytest.raises(NotImplementedError) as err:
        sr.require_torch_pipelining()
    message = str(err.value)
    assert f"torch {torch.__version__}" in message
    assert "PipelineStage._retrieve_recv_grads is missing" in message
    assert "PipelineStage.forward_one_chunk(chunk, args, kwargs) has no 'fwd_chunk_id'" in message
    assert "schedules._add_reduce_grad(actions, n) has no 'n_microbatches'" in message
    assert "_ComputationType.WAIT_REDUCE_GRAD is missing" in message
    assert (
        "PipelineStage.backward_one_chunk" not in message
    )  # the members that are as expected are not listed


@pytest.mark.parametrize("member", ["_add_reduce_grad", "_add_unshard_reshard"])
def test_the_action_list_helper_refuses_a_missing_member_by_name_on_any_torch(monkeypatch, member):
    """``torch_lowered_actions`` reads torch's private ``_add_reduce_grad`` and ``_add_unshard_reshard``: a torch without one is refused
    by name (``NotImplementedError``), not by a ``TypeError`` from calling ``None``. Not marked: it runs on every torch.
    """
    from torch.distributed.pipelining import schedules

    monkeypatch.setattr(schedules, member, None, raising=False)
    with pytest.raises(NotImplementedError, match=rf"schedules\.{member} is missing"):
        sr.torch_lowered_actions("1f1b", 2, 1, 4, 0)


def test_the_runner_and_the_recorder_check_torch_at_setup(monkeypatch):
    from torch.distributed.pipelining import PipelineStage

    monkeypatch.setattr(PipelineStage, "_retrieve_recv_activations", None, raising=False)
    with pytest.raises(NotImplementedError, match=r"PipelineStage\._retrieve_recv_activations is missing"):
        sr.SliceRunner(_cfg(), torch.nn.Module())
    with pytest.raises(NotImplementedError, match=r"PipelineStage\._retrieve_recv_activations is missing"):
        sr.PipelineRecorder(2, 1, 0, "1f1b", 2)


@pytest.mark.parametrize("member", ["_add_send_recv", "_add_wait_send"])
@pytest.mark.parametrize(
    "call",
    [
        lambda: sr.torch_lowered_actions("1f1b", 2, 1, 4, 0),
        lambda: sr._comm_lists("1f1b", 2, 1, 4),
        lambda: sr.simulate_schedule("1f1b", 2, 1, 4, lockstep=True),
    ],
    ids=["torch_lowered_actions", "comm_lists", "simulate_schedule"],
)
def test_the_send_and_receive_lowering_helpers_refuse_a_missing_member_by_name(monkeypatch, call, member):
    """The helpers that read torch's send / receive lowering (``_add_send_recv``, ``_add_wait_send``) refuse a torch without one by name
    (``NotImplementedError``), not by calling ``None`` or by an ``ImportError``. Not marked: it runs on every torch.
    """
    from torch.distributed.pipelining import schedules

    monkeypatch.setattr(schedules, member, None, raising=False)
    with pytest.raises(NotImplementedError, match=rf"schedules\.{member} is missing"):
        call()


def test_a_missing_send_wait_kind_is_named_by_the_simulator(monkeypatch):
    from torch.distributed.pipelining import schedules

    kinds = {name: name for name in sr._COMPUTATION_TYPES if name != "WAIT_SEND_F"}
    monkeypatch.setattr(schedules, "_ComputationType", types.SimpleNamespace(**kinds))
    with pytest.raises(NotImplementedError, match=r"_ComputationType\.WAIT_SEND_F is missing"):
        sr.simulate_schedule("1f1b", 2, 1, 4, lockstep=True)


# ------------------------------------------------------------------------------------------------ torch's action lists


@requires_torch_pipelining
@pytest.mark.parametrize(
    "schedule,types", [("interleaved", {"F": 16, "B": 16}), ("zbv", {"F": 16, "I": 16, "W": 16})]
)
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_every_stage_of_the_rank_runs_every_micro_batch_once_per_action_type(schedule, types, rank):
    cfg = sr.SliceConfig.from_mapping(dict(BASE, rank=rank, schedule=schedule))
    order = sr.torch_pipeline_order(schedule, 4, 2, 8, rank)
    for kind, count in types.items():
        assert sum(1 for k, _, _ in order if k == kind) == count
    for stage in cfg.stage_ids():
        for kind in types:
            assert sorted(m for k, s, m in order if k == kind and s == stage) == list(range(8)), (kind, stage)
    assert {s for _, s, _ in order} == set(cfg.stage_ids())
    # a forward comes before the backward of its micro-batch, and an I before its W
    pos = {a: i for i, a in enumerate(order)}
    for kind_b in ("B", "I"):
        for (k, s, m), i in pos.items():
            if k == kind_b:
                assert pos[("F", s, m)] < i
    for (k, s, m), i in pos.items():
        if k == "W":
            assert pos[("I", s, m)] < i


@requires_torch_pipelining
@pytest.mark.parametrize("micro", [2, 4])
def test_zbv_runs_fewer_micro_batches_than_the_pipeline_is_deep(micro):
    order = sr.torch_pipeline_order("zbv", 4, 2, micro, 0)
    assert {m for _, _, m in order} == set(range(micro)) and len(order) == 3 * 2 * micro


@requires_torch_pipelining
def test_interleaved_refuses_micro_batches_that_do_not_fill_its_rounds():
    with pytest.raises(ValueError, match="multiple of its rounds"):
        sr.torch_pipeline_order("interleaved", 4, 2, 9, 0)


# ------------------------------------------------------------------------------------------------ the lowered list (FSDP2 actions) and 1f1b


def test_1f1b_has_one_chunk_per_rank():
    assert sr.SliceConfig.from_mapping(
        dict(pp=4, V=1, rank=2, microbatches=8, schedule="1f1b")
    ).stage_ids() == [2]
    with pytest.raises(ValueError, match="1f1b has one chunk per rank"):
        sr.SliceConfig.from_mapping(dict(pp=4, V=2, rank=2, microbatches=8, schedule="1f1b"))


@requires_torch_pipelining
def test_1f1b_refuses_fewer_micro_batches_than_stages_as_torch_does():
    with pytest.raises(ValueError, match="microbatches >= pp"):
        sr.SliceConfig.from_mapping(dict(pp=4, V=1, rank=2, microbatches=2, schedule="1f1b"))
    with pytest.raises(ValueError, match="microbatches >= pp"):
        sr.torch_lowered_actions("1f1b", 4, 1, 3, 0)
    assert (
        sr.SliceConfig.from_mapping(dict(pp=4, V=1, rank=2, microbatches=4, schedule="1f1b")).microbatches
        == 4
    )


@requires_torch_pipelining
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
@pytest.mark.parametrize("micro", [4, 6, 8])
def test_1f1b_order_is_the_step_order_of_torch_with_the_reduction_at_the_end(rank, micro):
    order = sr.torch_lowered_actions("1f1b", 4, 1, micro, rank)
    compute = sr.compute_actions(order)
    warmup = min(micro, 4 - rank)
    assert compute[:warmup] == [("F", rank, m) for m in range(warmup)]
    assert sorted(m for k, _, m in compute if k == "F") == list(range(micro))
    assert [m for k, _, m in compute if k == "B"] == list(range(micro))  # backwards in order
    assert order[-2:] == [("REDUCE_GRAD", rank, None), ("WAIT_REDUCE_GRAD", rank, None)]
    assert order[-3][0] == "B"
    # torch's one-stage schedule has no UNSHARD / RESHARD: FSDP's own hooks gather and release
    assert {k for k, _, _ in order} == {"F", "B", "REDUCE_GRAD", "WAIT_REDUCE_GRAD"}
    # after the warm-up: a backward, then a forward, until the forwards are used up
    steady = compute[warmup:]
    assert all(
        steady[i][0] == ("B" if i % 2 == 0 else "F") for i in range(min(len(steady), 2 * (micro - warmup)))
    )


@requires_torch_pipelining
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_1f1b_order_equals_the_pipeline_order_torch_models_where_that_model_is_exact(rank):
    """``Schedule1F1B.pipeline_order`` numbers the first forward of the last stage 1, so the last stage is not compared."""
    pytest.importorskip("torch.distributed.pipelining")
    obj = sr._bare_schedule("1f1b", 4, 1, 8)
    modelled = sr.order_from_actions(obj._get_pipeline_order()[rank], 4, 8)
    assert modelled == sr.torch_lowered_actions("1f1b", 4, 1, 8, rank)


@requires_torch_pipelining
@pytest.mark.parametrize("schedule", ["interleaved", "zbv"])
@pytest.mark.parametrize("rank", [0, 1, 3])
def test_the_lowered_list_places_unshard_reshard_and_the_reduction_as_torch_does(schedule, rank):
    cfg = sr.SliceConfig.from_mapping(dict(BASE, rank=rank, schedule=schedule))
    full = sr.torch_lowered_actions(schedule, 4, 2, 8, rank)
    assert sr.compute_actions(full) == sr.torch_pipeline_order(schedule, 4, 2, 8, rank)
    for stage in cfg.stage_ids():
        mine = [(i, a[0]) for i, a in enumerate(full) if a[1] == stage]
        kinds = [k for _, k in mine]
        # every stage is gathered before its first compute action and released after its last, and reduced once
        first_compute = next(i for i, k in mine if k in sr.COMPUTE_ACTIONS)
        assert any(k == "UNSHARD" and i < first_compute for i, k in mine)
        assert kinds.count("REDUCE_GRAD") == 1 and kinds.count("WAIT_REDUCE_GRAD") == 1
        reduce_at = next(i for i, k in mine if k == "REDUCE_GRAD")
        # the reduction directly follows the last backward-like action of the stage, and its wait follows it
        last_bwd = max(i for i, k in mine if k in ("B", "W"))
        assert reduce_at > last_bwd and full[reduce_at + 1] == ("WAIT_REDUCE_GRAD", stage, None)
        assert sum(1 for k in kinds if k == "UNSHARD") == sum(1 for k in kinds if k == "RESHARD")


@requires_torch_pipelining
def test_order_from_actions_keeps_the_fsdp_actions_and_refuses_what_it_does_not_run():
    from torch.distributed.pipelining.schedules import _Action, _ComputationType

    c = _ComputationType
    acts = [
        _Action(0, c.UNSHARD, None),
        _Action(0, c.FORWARD, 0),
        None,
        _Action(0, c.FULL_BACKWARD, 0),
        _Action(0, c.REDUCE_GRAD, None),
        _Action(0, c.WAIT_REDUCE_GRAD, None),
        _Action(0, c.RESHARD, None),
    ]
    assert sr.order_from_actions(acts, 2, 1) == [
        ("UNSHARD", 0, None),
        ("F", 0, 0),
        ("B", 0, 0),
        ("REDUCE_GRAD", 0, None),
        ("WAIT_REDUCE_GRAD", 0, None),
        ("RESHARD", 0, None),
    ]
    with_comms = acts + [_Action(0, c.SEND_F, 0)]
    with pytest.raises(ValueError, match="SEND_F is not supported by the slice runner"):
        sr.order_from_actions(with_comms, 2, 1)
    assert sr.order_from_actions(with_comms, 2, 1, skip=("SEND_F",)) == sr.order_from_actions(acts, 2, 1)


def _mesh(ep=False, **dims):
    """A stand-in for the parallel mesh: ``dims`` and ``ep_mesh`` are all the refusal reads."""
    from types import SimpleNamespace

    base = dict(tp=1, dp_replicate=1, cp=1)
    return SimpleNamespace(dims=SimpleNamespace(**dict(base, **dims)), ep_mesh=object() if ep else None)


@requires_torch_pipelining
@pytest.mark.parametrize(
    "kw,match",
    [
        (dict(ep=True), "expert parallelism"),
        (dict(tp=2), "tensor parallelism"),
        (dict(dp_replicate=2), "hybrid sharding"),
        (dict(cp=2), "context parallelism"),
    ],
    ids=["ep", "tp", "dp_replicate", "cp"],
)
def test_the_runner_refuses_fsdp_on_a_mesh_it_does_not_shard_for(kw, match):
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=0, schedule="1f1b", microbatches=4))
    with pytest.raises(NotImplementedError, match=f"not supported yet with {match}"):
        sr.SliceRunner(cfg, torch.nn.Module(), fsdp={"pmesh": _mesh(**kw)})


@requires_torch_pipelining
def test_a_runner_on_an_fsdp2_model_wants_fsdp_and_an_unwrapped_model(world_of_one):
    """The runner shards the chunks itself: a model with FSDP2 units is refused, and ``fsdp`` needs the mesh."""
    from torch.distributed.fsdp import fully_shard

    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="wan", schedule="1f1b", M=4, layers=2)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=0, schedule="1f1b", microbatches=4))
    model = sw._build(spec, cfg)
    with pytest.raises(ValueError, match="fsdp needs the parallel mesh"):
        sr.SliceRunner(cfg, model, fsdp={})
    fully_shard(next(iter(model.blocks.values())))
    with pytest.raises(NotImplementedError, match="shards the chunks itself"):
        sr.SliceRunner(cfg, model)


def test_chunk_parameter_names_are_the_full_model_names(world_of_one):
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="wan", schedule="zbv", M=4, layers=4)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(
        dict(pp=2, V=2, rank=1, schedule="zbv", microbatches=4)
    )  # stages 1 and 2
    model = sw._build(spec, cfg)
    chunks = sr.stage_chunks(model, cfg)
    full = {n for n, _ in model.named_parameters()}
    got = {n for c in chunks for n, _ in c.named_model_parameters()}
    assert got == full and len(got) == len(list(model.parameters()))
    assert chunks[0].block_names == ("blocks.1",) and chunks[1].block_names == ("blocks.2",)


# ------------------------------------------------------------------------------------------------ neighbours and the recording


def test_synthetic_neighbours_are_seeded_exact_shape_and_dtype_and_device_independent():
    meta = (((1, 5, 8), torch.float32), ((1, 8), torch.bfloat16), ((2,), torch.long))
    a, b = sr.SyntheticNeighbours(meta, 3), sr.SyntheticNeighbours(meta, 3)
    x, y = a.recv_forward(2, 5), b.recv_forward(2, 5)
    assert [(tuple(t.shape), t.dtype) for t in x] == [(s, d) for s, d in meta]
    assert all(torch.equal(p, q) for p, q in zip(x, y))
    assert not torch.equal(x[0], a.recv_forward(2, 6)[0]) and not torch.equal(x[0], a.recv_forward(3, 5)[0])
    assert not torch.equal(x[0], a.recv_backward(2, 5)[0])  # forward and backward draws differ
    assert not torch.equal(x[0], sr.SyntheticNeighbours(meta, 4).recv_forward(2, 5)[0])
    assert int(x[2].abs().sum()) == 0  # a non-floating tensor is zeros


def test_a_recording_round_trips_through_a_file_and_refuses_mixed_signatures(tmp_path):
    rec = sr.Recording(4, 2, 1, "zbv", 8)
    rec.forward[(1, 0)] = (torch.randn(2, 3), torch.randn(4))
    rec.backward[(1, 0)] = (torch.randn(2, 3), torch.randn(4))
    path = str(tmp_path / "r.pt")
    rec.save(path)
    back = sr.Recording.load(path)
    assert back.forward.keys() == rec.forward.keys() and back.carry_meta() == rec.carry_meta()
    assert all(torch.equal(a, b) for a, b in zip(back.forward[(1, 0)], rec.forward[(1, 0)]))
    rec.forward[(5, 0)] = (torch.randn(2, 4),)
    with pytest.raises(ValueError, match="different carry signatures"):
        rec.carry_meta()


def test_a_recording_keeps_none_gradient_slots_in_place(tmp_path):
    rec = sr.Recording(4, 2, 1, "zbv", 8)
    rec.forward[(1, 0)] = (torch.randn(2, 3), torch.randn(4))
    rec.backward[(1, 0)] = (None, torch.randn(4))
    path = str(tmp_path / "r.pt")
    rec.save(path)
    back = sr.Recording.load(path)
    assert back.backward[(1, 0)][0] is None and back.backward[(1, 0)][1].shape == (4,)
    assert back.carry_meta() == (((2, 3), torch.float32), ((4,), torch.float32))
    got = sr.ReplayNeighbours(back).recv_backward(1, 0)
    assert got[0] is None and torch.equal(got[1], rec.backward[(1, 0)][1])


@requires_torch_pipelining
def test_the_recorder_keeps_the_position_of_a_none_gradient():
    class FakeStage:
        stage_index = 0

        def forward_one_chunk(self, *a, **k):
            return None

        backward_one_chunk = backward_weight_one_chunk = forward_one_chunk

        def _retrieve_recv_activations(self, chunk_id):
            return ()

        def _retrieve_recv_grads(self, chunk_id):
            return (None, torch.ones(2))

    st = FakeStage()
    rec = sr.PipelineRecorder(4, 2, 0, "zbv", 8).attach([st])
    st._retrieve_recv_grads(3)
    got = rec.recording().backward[(0, 3)]
    assert got[0] is None and torch.equal(got[1], torch.ones(2))


def test_replay_names_what_is_missing():
    rec = sr.Recording(4, 2, 1, "zbv", 8)
    with pytest.raises(KeyError, match="no forward tensors for stage 5, micro-batch 3"):
        sr.ReplayNeighbours(rec).recv_forward(5, 3)


# ---- the replayed receive on a CUDA device: pinned source, one asynchronous copy, no CPU clone, no host wait


@pytest.fixture
def fake_pinning(monkeypatch):
    """A CPU stand-in for page-locked memory: ``pin_memory`` returns a marked copy and ``is_pinned`` says whether a tensor is marked
    (the marked tensors are kept alive, so a freed address is never taken for one)."""
    marked = {}

    def pin_memory(self, *args, **kwargs):
        t = self.clone()
        marked[t.data_ptr()] = t
        return t

    def is_pinned(self, *args, **kwargs):
        return self.data_ptr() in marked

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_memory)
    monkeypatch.setattr(torch.Tensor, "is_pinned", is_pinned)
    return marked


class _HostTensor:
    """A host tensor that records how it is copied: what ``ReplayNeighbours`` asks of a source on a device it cannot reach on this host.
    ``clone`` is a CPU copy of the carry, ``to`` the copy to the device."""

    def __init__(self, pinned=True):
        self.pinned, self.calls = pinned, []

    def is_pinned(self):
        return self.pinned

    def detach(self):
        return self

    def clone(self):
        self.calls.append("clone")
        return self

    def to(self, device, non_blocking=False):
        self.calls.append(("to", device, non_blocking))
        return object()


def _fake_recording():
    host = {k: (_HostTensor(), None, _HostTensor()) for k in ("f", "b")}
    rec = sr.Recording(2, 1, 1, "1f1b", 8, {(1, 0): host["f"]}, {(0, 3): host["b"]})
    return rec, host


def test_a_replayed_receive_on_cuda_is_one_non_blocking_copy_with_no_cpu_clone():
    """The copy call itself: ``non_blocking=True`` from a pinned tensor is ``cudaMemcpyAsync`` on the current stream (no
    ``memcpy_and_sync``, so no ``hipMemcpyWithStream`` and no wait of the host for the stream), and nothing is copied on the host
    first (a ``clone`` of the carry is a second host copy of it inside the loop)."""
    rec, host = _fake_recording()
    nb = sr.ReplayNeighbours(rec, "cuda")
    for received, tensors in ((nb.recv_forward(1, 0), host["f"]), (nb.recv_backward(0, 3), host["b"])):
        assert len(received) == 3 and received[1] is None  # a None gradient slot stays in place
        for t in (tensors[0], tensors[2]):
            assert t.calls == [("to", torch.device("cuda"), True)]  # one copy, asynchronous, no clone
        assert received[0] is not received[2]  # each receive tensor is its own new device tensor


def test_a_replayed_receive_on_cuda_refuses_a_pageable_source(fake_pinning):
    """A source that is not pinned would be copied with the host blocked until the stream has drained, so the next action would
    start on an idle GPU. It is refused before any copy (a real copy to ``cuda`` here would raise something else).
    """
    rec = sr.Recording(
        2, 1, 1, "1f1b", 8, {(1, 0): (torch.ones(3), torch.ones(2))}, {(0, 3): (None, torch.ones(2))}
    )
    nb = sr.ReplayNeighbours(rec, "cuda")
    with pytest.raises(
        ValueError, match=r"forward tensor of stage 1, micro-batch 0 is in pageable host memory.*pin_memory"
    ):
        nb.recv_forward(1, 0)
    with pytest.raises(
        ValueError, match=r"backward tensor of stage 0, micro-batch 3 is in pageable host memory"
    ):
        nb.recv_backward(0, 3)
    rec.forward[(1, 0)] = (
        rec.forward[(1, 0)][0].pin_memory(),
        torch.ones(2),
    )  # one pinned, one pageable: still refused
    with pytest.raises(ValueError, match="pageable host memory"):
        nb.recv_forward(1, 0)


def test_pin_memory_pins_every_recorded_tensor_in_place_and_keeps_the_values(fake_pinning):
    rec = sr.Recording(2, 1, 1, "1f1b", 8)
    rec.forward[(1, 0)] = (torch.randn(2, 3), torch.randn(4, dtype=torch.bfloat16))
    rec.backward[(0, 3)] = (None, torch.randn(4))
    before = {k: v for table in (rec.forward, rec.backward) for k, v in table.items()}
    assert rec.pin_memory() is rec
    for table in (rec.forward, rec.backward):
        for key, tensors in table.items():
            assert len(tensors) == len(before[key])
            for old, new in zip(before[key], tensors):
                if old is None:
                    assert new is None
                else:
                    assert new.is_pinned() and not old.is_pinned()
                    assert new.dtype == old.dtype and torch.equal(new, old)  # same bits
    again = {k: v for table in (rec.forward, rec.backward) for k, v in table.items()}
    rec.pin_memory()
    assert all(
        a is b for k in again for a, b in zip(again[k], (rec.forward | rec.backward)[k])
    )  # nothing is pinned twice


def test_a_replay_on_the_cpu_is_an_independent_copy_equal_to_the_recorded_bits(tmp_path):
    """The CPU path is the one the CPU proofs run: a copy of the recorded tensor (the stage may write in it), bitwise equal."""
    rec = sr.Recording(2, 1, 1, "1f1b", 8)
    rec.forward[(1, 0)] = (torch.randn(2, 3), torch.randn(4, dtype=torch.bfloat16))
    rec.backward[(0, 3)] = (None, torch.randn(4))
    nb = sr.ReplayNeighbours(rec)
    for got, want in (
        (nb.recv_forward(1, 0), rec.forward[(1, 0)]),
        (nb.recv_backward(0, 3), rec.backward[(0, 3)]),
    ):
        for g, w in zip(got, want):
            assert (g is None) == (w is None)
            if g is not None:
                assert g.dtype == w.dtype and torch.equal(g, w) and g.data_ptr() != w.data_ptr()
    before = rec.forward[(1, 0)][0].clone()
    nb.recv_forward(1, 0)[0].zero_()  # a write in the received tensor does not reach the recording
    assert torch.equal(rec.forward[(1, 0)][0], before)


@requires_torch_pipelining
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_slice_runner_pins_the_recording_it_reads_itself_on_a_cuda_device_only(
    tmp_path, monkeypatch, device
):
    rec = sr.Recording(
        4, 2, 2, "interleaved", 8
    )  # of another layout: the runner refuses it after it has read (and pinned) the file
    rec.forward[(1, 0)] = (torch.ones(2),)
    path = str(tmp_path / "r.pt")
    rec.save(path)
    pinned = []
    monkeypatch.setattr(sr.Recording, "pin_memory", lambda self: pinned.append(self) or self)
    monkeypatch.setattr(
        sr, "torch_lowered_actions", lambda *a, **k: []
    )  # the action list is not what this test is about
    monkeypatch.setattr(sr, "compute_actions", lambda actions: [])
    cfg = _cfg(neighbours={"mode": "replay", "path": path})
    with pytest.raises(ValueError, match="recording is of"):
        sr.SliceRunner(cfg, torch.nn.Module(), device=device)
    assert len(pinned) == (1 if device == "cuda" else 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_replayed_receive_on_a_gpu_equals_the_old_copy_and_does_not_synchronise_the_host():
    """GPU only. Bitwise equal to the former ``clone().to(device)``, and ``set_sync_debug_mode('error')`` (which turns every
    ``memcpy_and_sync`` / stream synchronisation into an error) stays quiet around the receives; the former copy trips it.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    rec = sr.Recording(2, 1, 1, "1f1b", 8)
    rec.forward[(1, 0)] = (torch.randn(1, 64, 32), torch.randn(1, 16, 48), torch.randn(1, 32))
    rec.backward[(0, 3)] = (None, torch.randn(1, 32))
    old = {
        k: tuple(None if t is None else t.clone().to(device) for t in v)
        for k, v in {**rec.forward, **rec.backward}.items()
    }
    rec.pin_memory()
    nb = sr.ReplayNeighbours(rec, device)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = {(1, 0): nb.recv_forward(1, 0), (0, 3): nb.recv_backward(0, 3)}
        with pytest.raises(RuntimeError):  # the detector sees the former path
            rec.forward[(1, 0)][0].clone().to(device)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    for key, tensors in got.items():
        for g, o in zip(tensors, old[key]):
            assert (g is None) == (o is None)
            if g is not None:
                assert g.device == o.device and g.dtype == o.dtype and torch.equal(g, o)


@requires_torch_pipelining
def test_a_recording_of_another_layout_is_refused():
    rec = sr.Recording(4, 2, 2, "interleaved", 8)  # rank 2's recording for a slice of rank 1
    cfg = _cfg(neighbours={"mode": "replay", "path": "unused"})
    with pytest.raises(ValueError, match="recording is of"):
        sr.SliceRunner(cfg, torch.nn.Module(), recording=rec)


# ------------------------------------------------------------------------------------------------ a slice on a world of one process


@pytest.fixture
def world_of_one():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        from primus.backends.diffusion.diffusers import components

        components.load_all()
        yield
    finally:
        options.load(
            {}
        )  # the slice tests load model options (token-choice router, ...) that other test modules must not inherit
        dist.destroy_process_group()


@requires_torch_pipelining
@pytest.mark.parametrize("schedule", ["interleaved", "zbv"])
def test_a_synthetic_slice_of_a_middle_rank_runs_on_a_world_of_one(world_of_one, schedule):
    """Virtual rank 2 of PP4 x V2 (no stage 0, no recording: the carry signature comes from a meta model), neighbours made up: it runs
    torch's action list, fills every parameter's gradient, is deterministic per seed, and a different seed moves the gradients.
    """
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="wan", schedule=schedule, M=8)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=4, V=2, rank=2, schedule=schedule, microbatches=8))
    meta = sw._carry_meta(spec)

    def run(seed):
        out, _ = sw._slice(spec, cfg, None, seed=seed, carry_meta=meta)
        return out

    a, b, c = run(1), run(1), run(2)
    assert list(a["result"].trace) == sr.torch_pipeline_order(schedule, 4, 2, 8, 2)
    assert len(a["result"].times) == len(a["result"].trace) and all(t >= 0 for _, t in a["result"].times)
    assert a["result"].losses == {}  # rank 2 does not own the last stage
    assert a["grads"] and all(torch.isfinite(g).all() for g in a["grads"].values())
    assert all(torch.equal(g, b["grads"][n]) for n, g in a["grads"].items())
    assert any(not torch.equal(g, c["grads"][n]) for n, g in a["grads"].items())


def _fsdp_slice_of_rank_0(schedule, reshard, route="fsdp", **policy):
    """Rank 0 of PP2 x V2 (the prologue and, for the V placement, the loss stage too) on a world of one, every chunk an FSDP2 root.
    ``route``: ``fsdp`` (the runner shards the chunks) or ``chunks`` (the chunks are sharded first and handed over).
    """
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="wan", schedule=schedule, M=4, layers=4)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=2, rank=0, schedule=schedule, microbatches=4))
    model = sw._build(spec, cfg)
    pm = build_mesh(resolve_dims(1), "cpu")
    if route == "chunks":
        chunks = sr.shard_chunks(sr.stage_chunks(model, cfg), pm, reshard_after_forward=reshard, **policy)
        runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, chunks=chunks)
    else:
        runner = sr.SliceRunner(
            cfg, model, loss_fn=sw.loss_fn, fsdp=dict(pmesh=pm, reshard_after_forward=reshard, **policy)
        )
    return spec, cfg, model, runner, sw


@requires_torch_pipelining
@pytest.mark.parametrize("route", ["fsdp", "chunks"])
def test_zbv_refuses_fsdp2_units_that_reshard_after_forward(world_of_one, route):
    """Torch's input / weight backward split finds no parameters to differentiate in a unit that resharded after its forward: the loss
    stage ends with no gradient and the others with wrong ones (relative L2 error 0.53 and 0.78 against reshard false, measured on this
    layout), with no error. The runner refuses it, on either route, and names the stage and the settings."""
    with pytest.raises(ValueError, match="reshard") as err:
        _fsdp_slice_of_rank_0("zbv", True, route)
    assert "stage 3" in str(err.value)
    for key in ("reshard_after_forward", "reshard_root_after_forward", "no_reshard_units"):
        assert f"primus_diffusion_parallel.{key}" in str(err.value)


@requires_torch_pipelining
@pytest.mark.parametrize("route", ["fsdp", "chunks"])
def test_zbv_refusal_names_the_chunk_root_when_only_the_root_reshards(world_of_one, route):
    """The wrap units stay gathered (``reshard_after_forward`` false) and the root is told to reshard: the root alone is refused. With
    ``reshard_after_forward`` true but every wrap unit in ``no_reshard_units`` and the root gathered, nothing reshards: accepted.
    """
    with pytest.raises(ValueError, match="reshard") as err:
        _fsdp_slice_of_rank_0("zbv", False, route, reshard_root_after_forward=True)
    listed = re.search(r"Units that reshard: (.*?)\. Set ", str(err.value)).group(1).split(", ")
    assert listed and all(u.endswith(" root") for u in listed), listed
    _fsdp_slice_of_rank_0(
        "zbv", True, route, no_reshard_units=frozenset({0}), reshard_root_after_forward=False
    )


@requires_torch_pipelining
@pytest.mark.parametrize("schedule,reshard", [("zbv", False), ("interleaved", True), ("interleaved", False)])
def test_an_fsdp2_slice_gives_every_parameter_a_gradient(world_of_one, schedule, reshard):
    """The configurations the runner accepts: a stage whose units stay gathered (the V schedule) or whose backward is not split
    (interleaved, either setting) ends the step with a gradient on every parameter, the loss stage included.
    """
    spec, cfg, model, runner, sw = _fsdp_slice_of_rank_0(schedule, reshard)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    runner.step(arg_mbs, kwarg_mbs)
    named = list(runner.named_parameters())
    # stage 0 holds 39 parameters (the prologue and a block); the loss stage 3 of the V placement 30, the block stage 2 of the looped one 27
    assert len(named) == (69 if schedule == "zbv" else 66)
    assert [n for n, p in named if p.grad is None] == []
    assert sum(1 for c in runner.chunks.values() for _ in c.parameters()) == len(named)


# ------------------------------------------------------------------------------------------------ the action times


class _FakeEvent:
    """A CUDA event stand-in: ``record`` stamps a counter, ``elapsed_time`` is the difference in ms."""

    clock = [0.0]
    synced = []

    def __init__(self):
        self.t = None

    def record(self):
        _FakeEvent.clock[0] += 1.0
        self.t = _FakeEvent.clock[0]

    def synchronize(self):
        _FakeEvent.synced.append(self)

    def elapsed_time(self, other):
        return (other.t - self.t) * 1000.0


def test_action_timer_on_a_cuda_device_uses_events_and_synchronises_once_at_the_end():
    _FakeEvent.clock[0], _FakeEvent.synced = 0.0, []
    timer = sr.ActionTimer("cuda", event=_FakeEvent)
    for a in (("F", 0, 0), ("F", 0, 1), ("B", 0, 0)):
        timer.start()
        timer.stop(a)
    assert _FakeEvent.synced == []  # nothing waits between actions
    assert timer.seconds() == [(("F", 0, 0), 1.0), (("F", 0, 1), 1.0), (("B", 0, 0), 1.0)]
    assert len(_FakeEvent.synced) == 1  # one wait, on the last event


def test_action_timer_on_the_cpu_uses_the_clock():
    ticks = iter([1.0, 4.0, 10.0, 10.5])
    timer = sr.ActionTimer("cpu", clock=lambda: next(ticks))
    timer.start()
    timer.stop(("F", 0, 0))
    timer.start()
    timer.stop(("W", 0, 0))
    assert timer.seconds() == [(("F", 0, 0), 3.0), (("W", 0, 0), 0.5)]


@requires_torch_pipelining
def test_the_receive_is_not_part_of_an_action_time(world_of_one, monkeypatch):
    """Every receive of the synthetic neighbours sleeps; the step takes at least that long, the recorded action times do not contain it."""
    import time

    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    pause, calls = 0.05, [0]

    def slow(original):
        def recv(self, stage, mb):
            calls[0] += 1
            time.sleep(pause)
            return original(self, stage, mb)

        return recv

    monkeypatch.setattr(sr.SyntheticNeighbours, "recv_forward", slow(sr.SyntheticNeighbours.recv_forward))
    monkeypatch.setattr(sr.SyntheticNeighbours, "recv_backward", slow(sr.SyntheticNeighbours.recv_backward))
    spec = dict(model="wan", schedule="interleaved", M=8)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=4, V=2, rank=2, schedule="interleaved", microbatches=8))
    meta = sw._carry_meta(spec)
    t0 = time.perf_counter()
    out, _ = sw._slice(spec, cfg, None, seed=1, carry_meta=meta)
    wall = time.perf_counter() - t0
    assert calls[0] > 0
    timed = sum(t for _, t in out["result"].times)
    assert wall >= calls[0] * pause  # the sleeps happened inside the step ...
    assert timed <= wall - 0.9 * calls[0] * pause  # ... and not inside the times


# ------------------------------------------------------------------------------------------------ the CP-local carry


#: image tokens on axis 1 only: the text travels between stages at its full length (each block splits it again, so a block sees T/cp but the
#: stage boundary carries T, which the stage glue builds the rotary table from), and the timestep embedding is not split
NUCLEUS_CP_SPLIT = (1, None, None)


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_the_cp_local_signature_divides_the_split_axes_on_the_nucleus_video_grid(cp):
    frames, h2, w2, width, text = 8, 65, 63, 6144, 1024  # 8 x 65 x 63 = 32,760 image tokens
    sig = (
        ((1, frames * h2 * w2, width), torch.bfloat16),
        ((1, text, width), torch.bfloat16),
        ((1, width), torch.bfloat16),
    )
    got = sr.cp_local_signature(sig, cp, NUCLEUS_CP_SPLIT)
    assert got == (
        ((1, 32760 // cp, width), torch.bfloat16),
        ((1, text, width), torch.bfloat16),
        ((1, width), torch.bfloat16),
    )


def test_the_cp_local_signature_refuses_what_it_cannot_split():
    sig = (((1, 10, 8), torch.float32), ((1, 8), torch.float32))
    assert sr.cp_local_signature(sig, 1, None) == sig
    with pytest.raises(ValueError, match="cp_split_dims"):
        sr.cp_local_signature(sig, 2, None)
    with pytest.raises(ValueError, match="does not divide over cp 4"):
        sr.cp_local_signature(sig, 4, (1, None))
    with pytest.raises(ValueError, match="2 entries for 3"):
        sr.cp_local_signature(sig + (((1,), torch.float32),), 2, (1, None))
    with pytest.raises(ValueError, match="no axis 3"):
        sr.cp_local_signature(sig, 2, (3, None))


def _tiny_nucleus_prologue_inputs(frames, h2, w2, text):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        ep_worker as ew,
    )

    full = PrimusNucleusMoEImageTransformer.load(
        {"arch": dict(ew.ARCH, num_layers=8), "seed": 0}, torch.float32, meta=True
    )
    on_meta = lambda *shape: torch.empty(*shape, device="meta")  # noqa: E731
    latents, t = on_meta(1, frames * h2 * w2, 16), on_meta(1)
    cond = {
        "encoder_hidden_states": on_meta(1, text, ew.ARCH["joint_attention_dim"]),
        "img_shapes": [(frames, h2, w2)],
    }
    plan = full.pp_plan()
    return (
        full,
        plan.first_args(full, latents, t, cond),
        tuple(latents.shape),
        dict(plan.stage_kwargs(full, latents, t, cond)),
    )


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_the_carry_from_the_prologue_is_the_cp_local_shape_on_a_tiny_nucleus_video_grid(cp):
    frames, h2, w2, text = 2, 4, 4, 8  # 32 image tokens
    full, args, shape, extra = _tiny_nucleus_prologue_inputs(frames, h2, w2, text)
    whole = sr.carry_meta_from_prologue(full, args, shape, extra)
    assert [s for s, _ in whole] == [(1, 32, 64), (1, 8, 48), (1, 64)]
    got = sr.carry_meta_from_prologue(full, args, shape, extra, cp=cp, cp_split_dims=NUCLEUS_CP_SPLIT)
    assert [s for s, _ in got] == [(1, 32 // cp, 64), (1, 8, 48), (1, 64)]


@requires_torch_pipelining
@pytest.mark.parametrize("cp", [1, 2])
def test_the_dry_run_of_chunk_zero_gives_the_cp_local_signature(world_of_one, cp):
    """A rank that owns stage 0 finds its carry signature from the first chunk's dry run on the full-sequence inputs."""
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="nucleus", tc=True, schedule="interleaved", M=4)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=2, rank=0, schedule="interleaved", microbatches=4, cp=cp))
    model = sw._build(spec, cfg)
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, cp_split_dims=NUCLEUS_CP_SPLIT)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    runner._setup(arg_mbs, kwarg_mbs)
    full = sw._carry_meta(spec)  # the one-block-stack signature of the whole sequence
    assert runner._carry_meta == sr.cp_local_signature(full, cp, NUCLEUS_CP_SPLIT)
    assert runner._carry_meta[0][0][1] == full[0][0][1] // cp and runner._carry_meta[2][0] == full[2][0]


@requires_torch_pipelining
def test_a_cp_slice_needs_the_split_axes_when_it_has_to_find_the_signature():
    with pytest.raises(ValueError, match="cp_split_dims"):
        sr.SliceRunner(_cfg(cp=2), torch.nn.Module())


@requires_torch_pipelining
def test_the_dry_run_of_chunk_zero_carries_the_text_whole_even_when_cp_does_not_divide_it(world_of_one):
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = dict(model="nucleus", tc=True, schedule="interleaved", M=4)
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=2, rank=0, schedule="interleaved", microbatches=4, cp=4))
    model = sw._build(spec, cfg)
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, cp_split_dims=NUCLEUS_CP_SPLIT)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    runner._setup(
        arg_mbs, kwarg_mbs
    )  # the tiny batch has 6 text tokens: not split between stages, so cp 4 does not refuse them
    full = sw._carry_meta(spec)
    assert runner._carry_meta[1][0] == full[1][0] and runner._carry_meta[0][0][1] == full[0][0][1] // 4


def test_a_model_provided_carry_function_replaces_the_axis_rule_for_cp_above_one():
    sig = (((1, 12, 8), torch.float32), ((1, 8), torch.float32))
    calls = []

    def model_fn(signature, cp):
        calls.append(cp)
        return (
            tuple(((shape[0], shape[1] // cp) + shape[2:], dtype) for shape, dtype in signature[:1])
            + signature[1:]
        )

    assert sr.cp_local_signature(sig, 1, model_fn) == sig and calls == []
    assert sr.cp_local_signature(sig, 3, model_fn) == (
        ((1, 4, 8), torch.float32),
        ((1, 8), torch.float32),
    ) and calls == [3]


# ------------------------------------------------------------------------------------------------ step 1: the runner as a trainer drives it


def _wan_spec(layers=2):
    return dict(model="wan", schedule="1f1b", M=4, layers=layers)


def test_the_models_bare_parameter_is_the_chunks_after_the_chunk_replaces_it(world_of_one):
    """A bare ``nn.Parameter`` of the model (Wan's ``scale_shift_table``) is registered on the chunk as ``_own_<name>``. When the chunk
    becomes an FSDP2 root its entry is replaced by the shard and the model keeps the old object: ``bind_parameters`` points the model at
    the chunk's (at rest and after the sharding), so ``model.named_parameters()`` and the runner's agree. Simulated here by replacing the
    chunk's entry the way ``fully_shard`` does; the FSDP2 run itself is in ``slice_trainer_worker``."""
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = _wan_spec()
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=1, schedule="1f1b", microbatches=4))
    model = sw._build(spec, cfg)
    chunks = sr.stage_chunks(model, cfg)
    mine = {n: id(p) for n, p in model.named_parameters()}
    chunk = {n: id(p) for n, p in sr.chunk_named_parameters(chunks)}
    assert mine == chunk and "scale_shift_table" in mine
    old = model.scale_shift_table
    chunks[0]._parameters["_own_scale_shift_table"] = torch.nn.Parameter(old.detach().clone())
    stale = {n: id(p) for n, p in model.named_parameters()}
    assert stale != {n: id(p) for n, p in sr.chunk_named_parameters(chunks)}  # the trap
    chunks[0].bind_parameters()
    assert model.scale_shift_table is chunks[0]._parameters["_own_scale_shift_table"]
    assert {n: id(p) for n, p in model.named_parameters()} == {
        n: id(p) for n, p in sr.chunk_named_parameters(chunks)
    }


@requires_torch_pipelining
def test_a_runner_takes_chunks_the_caller_made_and_checks_their_stages(world_of_one):
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = _wan_spec()
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=1, schedule="1f1b", microbatches=4))
    model = sw._build(spec, cfg)
    chunks = sr.stage_chunks(model, cfg)
    with pytest.raises(ValueError, match="either fsdp= .* or chunks="):
        sr.SliceRunner(cfg, model, chunks=chunks, fsdp={"pmesh": None})
    other = sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=0, schedule="1f1b", microbatches=4))
    with pytest.raises(ValueError, match="chunks= holds the stages"):
        sr.SliceRunner(other, model, chunks=chunks)
    runner = sr.SliceRunner(cfg, model, chunks=chunks)
    assert list(runner.chunks.values()) == chunks


@requires_torch_pipelining
def test_three_steps_run_the_same_actions_and_keep_no_state_of_the_last(world_of_one):
    """The runner clears the stages' runtime state at the start of every step, as torch's schedule does: the action list of step 2 and 3
    equals step 1's, and the last stage's cached outputs are one step's worth, not three."""
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = _wan_spec()
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=1, schedule="1f1b", microbatches=4))
    model = sw._build(spec, cfg)
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, carry_meta=sw._carry_meta(spec))
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    results = [runner.step(arg_mbs, kwarg_mbs) for _ in range(3)]
    assert results[0].actions and all(r.actions == results[0].actions for r in results[1:])
    last = runner.stages[1]
    assert len(last.output_chunks) == 4  # this step's four micro-batches; without the clear 12
    assert not last._forward_chunk_states
    # the parameters stay the chunk's at rest
    assert {n: id(p) for n, p in model.named_parameters()} == {n: id(p) for n, p in runner.named_parameters()}


@requires_torch_pipelining
def test_a_runner_points_the_models_bare_parameter_at_the_chunks_after_set_up_and_after_every_step(
    world_of_one,
):
    """``fully_shard`` swaps the chunk's entry for the shard (and in a forward for the gathered parameter, back to the shard after it).
    Simulated: the entry is replaced before the runner is made (chunks the caller sharded) and again after every forward. The model's
    attribute is the chunk's entry at rest after the set-up and after each step; without the re-pointing it keeps a stale object.
    """
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = _wan_spec()
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=1, schedule="1f1b", microbatches=4))
    model = sw._build(spec, cfg)
    chunks = sr.stage_chunks(model, cfg)
    chunk, own = chunks[0], "_own_scale_shift_table"

    def replace(*_):
        chunk._parameters[own] = torch.nn.Parameter(chunk._parameters[own].detach().clone())

    def at_rest():
        return {n: id(p) for n, p in model.named_parameters()} == {
            n: id(p) for n, p in sr.chunk_named_parameters(chunks)
        }

    replace()
    assert not at_rest()  # the trap
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, carry_meta=sw._carry_meta(spec), chunks=chunks)
    assert model.scale_shift_table is chunk._parameters[own] and at_rest()
    chunk.register_forward_hook(replace)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    for _ in range(2):
        runner.step(arg_mbs, kwarg_mbs)
        assert model.scale_shift_table is chunk._parameters[own] and at_rest()
        assert {n: id(p) for n, p in model.named_parameters()} == {
            n: id(p) for n, p in runner.named_parameters()
        }


@requires_torch_pipelining
def test_use_recording_replays_another_recording_from_the_next_step_and_checks_it(world_of_one):
    """A trainer takes the recording of each step of the real run: ``use_recording`` swaps the replayed tensors between steps."""
    from tests.unit_tests.backends.diffusion.diffusers.distributed import (
        slice_worker as sw,
    )

    spec = _wan_spec()
    sw._load_options(spec)
    cfg = sr.SliceConfig.from_mapping(
        dict(
            pp=2,
            V=1,
            rank=1,
            schedule="1f1b",
            microbatches=4,
            neighbours={"mode": "replay", "path": "unused"},
        )
    )
    model = sw._build(spec, cfg)
    meta = sw._carry_meta(spec)

    def recording(seed, rank=1, shapes=None):
        syn = sr.SyntheticNeighbours(shapes or meta, seed)
        rec = sr.Recording(2, 1, rank, "1f1b", 4)
        for mb in range(4):
            rec.forward[(1, mb)] = syn.recv_forward(1, mb)
        return rec

    one, two = recording(1), recording(2)
    runner = sr.SliceRunner(cfg, model, loss_fn=sw.loss_fn, recording=one)
    arg_mbs, kwarg_mbs = sw._inputs(spec, model, cfg)
    first = runner.step(arg_mbs, kwarg_mbs)
    runner.use_recording(two)
    assert runner._recording is two and runner.neighbours.recording is two
    second = runner.step(arg_mbs, kwarg_mbs)
    again = runner.step(arg_mbs, kwarg_mbs)
    loss = lambda r: [float(r.losses[i]) for i in sorted(r.losses)]  # noqa: E731
    assert loss(first) != loss(second) and loss(second) == loss(
        again
    )  # the second step ran on the second recording
    with pytest.raises(ValueError, match="recording is of"):
        runner.use_recording(recording(3, rank=0))
    wider = tuple((tuple(shape[:-1]) + (shape[-1] + 1,), dtype) for shape, dtype in meta)
    with pytest.raises(ValueError, match="the stages were made for"):
        runner.use_recording(recording(4, shapes=wider))
    assert runner._recording is two  # a refused recording changes nothing
    synthetic = sr.SliceRunner(
        sr.SliceConfig.from_mapping(dict(pp=2, V=1, rank=1, schedule="1f1b", microbatches=4)),
        sw._build(spec, cfg),
        carry_meta=meta,
    )
    with pytest.raises(ValueError, match="needs neighbours: replay"):
        synthetic.use_recording(one)
