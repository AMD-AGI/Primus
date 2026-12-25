###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` under pipeline parallelism, single process: the scope of the stage-metadata dry runs, the refusals that stay
(CUDA-graph modes and backend, dynamic stage metadata, ``zbv`` without ``defer_wgrad``, the slice run, quantized linears) and the pass for
``1f1b``, ``gpipe``, the interleaved 1F1B, ``dualpipev`` and ``zbv`` with ``defer_wgrad``, the performance policy's compile default under PP,
the sequential first step of a compiled DualPipeV and the graph-count log line. The
multi-process cases are ``test_pp_compile_cpu.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    _eager_dry_run,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    fake_turbo_wgrad as fake,
)

# ---------------------------------------------------------------- the dry-run scope


def _graphs(block, x, scope=None):
    """Call a compiled block, inside ``scope`` when given, and return dynamo's graph count so far."""
    from torch._dynamo.utils import counters

    if scope is None:
        block(x)
    else:
        with scope:
            block(x)
    return counters["stats"]["unique_graphs"]


class _Block(torch.nn.Module):
    """A block of this module's own (dynamo does not compile torch's own ``nn.Linear``: its code is skipped)."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 3)

    def forward(self, x):
        return torch.relu(self.proj(x)) * 2


def _compiled_block():
    """A block compiled in place, as the compile hook does it, and a fresh dynamo state."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    block = _Block()
    block.compile(backend="eager", fullgraph=True)
    return block, torch.randn(2, 3)


def test_the_dry_run_runs_a_compiled_block_eagerly_when_compile_is_on(fresh_options):
    fresh_options.load({"primus_diffusion_compile": {"enable": True}})
    block, x = _compiled_block()
    with torch.no_grad():
        assert _graphs(block, x, _eager_dry_run()) == 0  # no no-grad cache entry from the dry run
    assert (
        _graphs(block, x) == 1
    )  # outside the scope the same block compiles (and the scope left nothing behind)


def test_a_run_without_compile_gets_no_scope(fresh_options):
    import contextlib

    fresh_options.load({})
    assert isinstance(_eager_dry_run(), contextlib.nullcontext)
    block, x = (
        _compiled_block()
    )  # a block compiled by hand: only the compile option decides what the dry run does
    assert _graphs(block, x, _eager_dry_run()) == 1


# ---------------------------------------------------------------- setup: what compile accepts and refuses under PP


def _validate(pp_section=None, compile_section=None, pp=2, grad_accum=2, moe_backend=None, **kw):
    """``validate_pp`` with the components' options declared and the given sections loaded."""
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.distributed.pp import validate_pp

    components.load_all()
    sections = {"primus_diffusion_compile": {"enable": True, **(compile_section or {})}}
    if pp_section is not None:
        sections["primus_diffusion_pp"] = pp_section
    if moe_backend is not None:
        sections["primus_diffusion_moe"] = {"expert_backend": moe_backend}
    from primus.backends.diffusion.diffusers import options

    options.load(sections)
    base = dict(
        sharding="zero3",
        cp=1,
        tp=1,
        lora=False,
        quantized=False,
        grad_accum=grad_accum,
        objective="flow_matching",
    )
    base.update(kw)
    return validate_pp(pp, **base)


@pytest.mark.parametrize(
    "pp_section,grad_accum",
    [
        (None, 2),
        ({"schedule": "1f1b"}, 2),
        ({"schedule": "gpipe"}, 2),
        ({"schedule": "1f1b", "virtual_stages": 2}, 8),
    ],
    ids=["default", "1f1b", "gpipe", "interleaved_1f1b"],
)
def test_compile_passes_setup_with_one_chunk_1f1b_gpipe_and_the_interleaved_1f1b(
    fresh_options, pp_section, grad_accum
):
    _validate(pp_section, grad_accum=grad_accum)


@pytest.mark.parametrize("mode", [None, "default", "max-autotune-no-cudagraphs"])
def test_the_modes_without_cuda_graphs_pass_setup(fresh_options, mode):
    _validate(compile_section={} if mode is None else {"mode": mode})


@pytest.mark.parametrize("mode", ["reduce-overhead", "max-autotune"])
@pytest.mark.parametrize(
    "pp_section,grad_accum",
    [({"schedule": "1f1b"}, 2), ({"schedule": "1f1b", "virtual_stages": 2}, 8)],
    ids=["1f1b", "interleaved_1f1b"],
)
def test_a_cuda_graph_mode_is_refused_under_pp(fresh_options, mode, pp_section, grad_accum):
    with pytest.raises(
        ValueError, match=rf"primus_diffusion_compile.mode: {mode} is refused with parallelism.pp_size > 1"
    ) as e:
        _validate(pp_section, compile_section={"mode": mode}, grad_accum=grad_accum)
    assert "max-autotune-no-cudagraphs" in str(e.value) and "output pool" in str(e.value)


@pytest.mark.parametrize(
    "pp_section,grad_accum",
    [({"schedule": "1f1b"}, 2), ({"schedule": "1f1b", "virtual_stages": 2}, 8)],
    ids=["1f1b", "interleaved_1f1b"],
)
def test_the_cudagraphs_backend_is_refused_under_pp(fresh_options, pp_section, grad_accum):
    with pytest.raises(
        ValueError,
        match=r"primus_diffusion_compile.backend: cudagraphs is refused with parallelism.pp_size > 1",
    ) as e:
        _validate(pp_section, compile_section={"backend": "cudagraphs"}, grad_accum=grad_accum)
    assert "max-autotune-no-cudagraphs" in str(e.value) and "output pool" in str(e.value)


def test_a_cuda_graph_mode_without_compile_enabled_is_not_a_pipeline_matter(fresh_options):
    _validate(compile_section={"enable": False, "mode": "reduce-overhead"})
    _validate(compile_section={"enable": False, "backend": "cudagraphs"})


ZBV_COMPILE_REFUSAL = (
    r"primus_diffusion_pp.schedule: zbv is refused with primus_diffusion_compile.enable: true without "
    r"primus_diffusion_pp.defer_wgrad: true: a compiled block's backward is one autograd node that torch's input / weight split "
    r"cannot divide, so every weight gradient is computed in the input step and the W steps would be empty"
)


def _validate_v(schedule, pp_section=None, moe=None, **kw):
    """``_validate`` of a two-chunk V schedule, with the expert backend ``moe`` when given."""
    section = {"schedule": schedule, "virtual_stages": 2, **(pp_section or {})}
    return _validate(section, grad_accum=8, moe_backend=moe, **kw)


def test_zbv_without_defer_wgrad_refuses_compile_with_the_way_out(fresh_options):
    with pytest.raises(ValueError, match=ZBV_COMPILE_REFUSAL) as e:
        _validate_v("zbv")
    msg = str(e.value)
    assert "the zero-bubble V would keep its bubbles" in msg
    assert "Use schedule: dualpipev or schedule: 1f1b with virtual_stages: 2, or leave compile off" in msg


def test_zbv_with_a_grouped_gemm_and_no_defer_wgrad_gets_the_compile_refusal_first(fresh_options):
    with pytest.raises(ValueError, match=ZBV_COMPILE_REFUSAL):
        _validate_v("zbv", moe="grouped_mm")


def test_zbv_with_defer_wgrad_passes_compile_setup(fresh_options, monkeypatch):
    # setup reads the signature of Turbo's grouped_gemm, which does not import on a host without a GPU
    fake.install(monkeypatch)
    _validate_v("zbv", {"defer_wgrad": True}, moe="grouped_mm")


def test_zbv_with_defer_wgrad_and_no_grouped_gemm_keeps_the_defer_refusal(fresh_options):
    with pytest.raises(ValueError, match=r"defer_wgrad: true defers .* needs .*expert_backend: grouped_mm"):
        _validate_v("zbv", {"defer_wgrad": True}, moe="loop")


@pytest.mark.parametrize("overlap", [None, "sequential", "threaded"])
def test_dualpipev_passes_compile_setup_with_and_without_defer_wgrad(fresh_options, monkeypatch, overlap):
    # setup reads the signature of Turbo's grouped_gemm, which does not import on a host without a GPU
    fake.install(monkeypatch)
    section = {} if overlap is None else {"overlap": overlap}
    _validate_v("dualpipev", section)
    _validate_v("dualpipev", {**section, "defer_wgrad": True}, moe="grouped_mm")
    _validate_v("dualpipev", section, moe="loop")


def test_a_zbv_run_without_compile_is_not_refused_for_it(fresh_options):
    _validate_v("zbv", compile_section={"enable": False})


def test_dynamic_stage_metadata_refuses_compile(fresh_options):
    with pytest.raises(
        ValueError,
        match=r"primus_diffusion_pp.stage_metadata: dynamic is refused with primus_diffusion_compile.enable: true",
    ):
        _validate({"schedule": "1f1b", "stage_metadata": "dynamic"})


def test_quantized_linears_still_refuse_compile_under_pp_with_the_old_message(fresh_options):
    with pytest.raises(ValueError, match="refused with a low-precision linear or attention backend"):
        _validate(quantized=True)


def test_the_slice_run_still_refuses_compile_with_the_old_message(fresh_options):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.distributed.pp import validate_pp

    options.load(
        {
            "primus_diffusion_compile": {"enable": True},
            "primus_diffusion_pp": {
                "virtual": dict(
                    pp=2,
                    V=1,
                    rank=1,
                    schedule="1f1b",
                    microbatches=4,
                    neighbours={"mode": "replay", "path": "rec_{pp_rank}_{dp_rank}_s{step}.pt"},
                )
            },
        }
    )
    with pytest.raises(
        ValueError,
        match=r"primus_diffusion_pp.virtual is refused with primus_diffusion_compile.enable: true: per-block compile was "
        r"gated on the stock forward only",
    ):
        validate_pp(1, "zero3", 1, 1, False, False, 4)


# ---------------------------------------------------------------- the performance policy's compile default under PP


def _resolved_compile(
    monkeypatch=None,
    default_on=None,
    pp=2,
    pp_section=None,
    compile_section=None,
    policy="performance",
    **facts,
):
    """The compile item a policy resolves for a pipeline run (``facts``: more ``Facts`` fields, e.g. a MoE router)."""
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.perf import policy as pol

    components.load_all()
    if default_on is not None:
        monkeypatch.setattr(pol, "COMPILE_PP_DEFAULT_ON", default_on)
    sections = {
        "primus_diffusion_perf": {"policy": policy},
        "primus_diffusion_parallel": {"sharding": "zero3"},
    }
    if pp_section is not None:
        sections["primus_diffusion_pp"] = pp_section
    if compile_section is not None:
        sections["primus_diffusion_compile"] = compile_section
    options.load(sections)
    return pol.resolve(pol.Facts(fsdp=True, pp=pp, has_wrap_units=True, **facts), {}).items[pol.K_COMPILE]


# a dense model: the schedules the default is on for, and the ones that stay opt-in
ON_SCHEDULES = [
    pytest.param(None, id="default_1f1b"),
    pytest.param({"schedule": "1f1b"}, id="1f1b"),
    pytest.param({"schedule": "1f1b", "virtual_stages": 2}, id="interleaved_1f1b"),
    pytest.param({"schedule": "dualpipev", "virtual_stages": 2, "defer_wgrad": True}, id="dualpipev_defer"),
    pytest.param(
        {"schedule": "dualpipev", "virtual_stages": 2, "defer_wgrad": True, "overlap": "threaded"},
        id="dualpipev_defer_threaded",
    ),
]
OPT_IN_SCHEDULES = [
    pytest.param({"schedule": "gpipe"}, "schedule: gpipe", id="gpipe"),
    pytest.param(
        {"schedule": "dualpipev", "virtual_stages": 2},
        "schedule: dualpipev and no defer_wgrad: true",
        id="dualpipev_without_defer",
    ),
    pytest.param(
        {"schedule": "zbv", "virtual_stages": 2, "defer_wgrad": True}, "schedule: zbv", id="zbv_defer"
    ),
]


def test_the_compile_default_under_pp_is_named_by_two_constants(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    assert pol.COMPILE_PP_DEFAULT_ON is True
    assert pol.COMPILE_PP_DEFAULT_SCHEDULES == ("1f1b", "dualpipev")


@pytest.mark.parametrize("pp_section", ON_SCHEDULES)
def test_the_performance_policy_turns_compile_on_under_pp_for_1f1b_and_dualpipev_with_defer_wgrad(
    fresh_options, pp_section
):
    item = _resolved_compile(pp_section=pp_section)
    assert item.value is True and item.source == "policy", (pp_section, item)


@pytest.mark.parametrize("pp_section,why", OPT_IN_SCHEDULES)
def test_the_performance_policy_keeps_compile_opt_in_under_pp_for_the_other_schedules(
    fresh_options, pp_section, why
):
    item = _resolved_compile(pp_section=pp_section)
    assert item.value is False and item.source == "pinned", (pp_section, item)
    assert why in item.note and "opt-in" in item.note and "enable: true" in item.note, item
    # an explicit enable is honoured for each of them
    assert _resolved_compile(pp_section=pp_section, compile_section={"enable": True}).value is True


def test_the_pp_compile_default_has_a_switch_and_pp_off_is_untouched(fresh_options, monkeypatch):
    item = _resolved_compile(monkeypatch, False)
    assert item.value is False and item.source == "pinned"
    assert "opt-in" in item.note and "COMPILE_PP_DEFAULT_ON" in item.note and "enable: true" in item.note
    # PP off: the generic default, whatever the constant says
    assert _resolved_compile(monkeypatch, False, pp=1).value is True


@pytest.mark.parametrize("pp_section", ON_SCHEDULES + [p.values[0] for p in OPT_IN_SCHEDULES])
def test_an_explicit_compile_enable_false_wins_under_pp_and_the_conservative_policy_is_unchanged(
    fresh_options, pp_section
):
    item = _resolved_compile(pp_section=pp_section, compile_section={"enable": False})
    assert item.value is False and item.source == "explicit", item
    item = _resolved_compile(pp_section=pp_section, policy="conservative")
    assert item.value is False and item.source == "default", item


@pytest.mark.parametrize("key", ["record_pipeline", "record_actions"])
def test_a_recording_pipeline_run_keeps_the_compile_default_off_and_an_explicit_true_wins(fresh_options, key):
    """The slice replays a recording bitwise only against an eager rank: a run that records keeps the default off, whatever the schedule."""
    path = (
        "/rec/{pp_rank}_{dp_rank}_s{step}.pt"
        if key == "record_pipeline"
        else "/rec/a_{pp_rank}_{dp_rank}.jsonl"
    )
    for pp_section in (
        {key: path},
        {key: path, "schedule": "dualpipev", "virtual_stages": 2, "defer_wgrad": True},
    ):
        item = _resolved_compile(pp_section=pp_section)
        assert item.value is False and item.source == "pinned", (pp_section, item)
        assert key in item.note and "eager" in item.note and "enable: true" in item.note, item
        assert _resolved_compile(pp_section=pp_section, compile_section={"enable": True}).value is True
    # a warm-up count alone records nothing
    item = _resolved_compile(pp_section={"record_warmup_steps": 2})
    assert item.value is True and item.source == "policy", item


def test_an_explicit_compile_enable_under_pp_is_honoured_by_the_policy(fresh_options):
    item = _resolved_compile(compile_section={"enable": True})
    assert item.value is True and item.source == "explicit"


@pytest.mark.parametrize(
    "pp_section,compile_section,why",
    [
        (
            {"schedule": "zbv", "virtual_stages": 2},
            None,
            "schedule: zbv without primus_diffusion_pp.defer_wgrad",
        ),
        (None, {"mode": "reduce-overhead"}, "mode: reduce-overhead"),
        (None, {"mode": "max-autotune"}, "mode: max-autotune"),
        (None, {"backend": "cudagraphs"}, "backend: cudagraphs"),
        ({"stage_metadata": "dynamic"}, None, "stage_metadata: dynamic"),
        (
            {
                "virtual": dict(
                    pp=2,
                    V=1,
                    rank=1,
                    schedule="1f1b",
                    microbatches=4,
                    neighbours="synthetic",
                )
            },
            None,
            "slice run",
        ),
    ],
    ids=["zbv", "reduce-overhead", "max-autotune", "cudagraphs", "dynamic_metadata", "slice"],
)
def test_the_pp_compile_default_stays_pinned_off_for_what_the_pipeline_refuses(
    fresh_options, monkeypatch, pp_section, compile_section, why
):
    """The default never injects a compile that setup would refuse: these pins come ahead of the schedule rule, whatever the schedule."""
    item = _resolved_compile(monkeypatch, True, pp_section=pp_section, compile_section=compile_section)
    assert item.value is False and item.source == "pinned" and why in item.note, item


# ---------------------------------------------------------------- the graph-count log line


def _engine_and_log(monkeypatch):
    """A pipeline engine without a process group or a model, and the lines it logs."""
    from primus.backends.diffusion.diffusers.distributed import pp
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

    lines = []
    monkeypatch.setattr(pp, "_log_rank_0", lines.append)
    return PipelineEngine.__new__(PipelineEngine), lines


def _graphs_counter(value, breaks=0, reason=None):
    """``reason``: the text of the break reasons' key (default: the deliberate break of a MoE layer run eagerly, with the address and
    the explanation dynamo appends after its first line)."""
    from torch._dynamo.utils import counters

    from primus.backends.diffusion.diffusers.compile.hook import DELIBERATE_BREAK

    counters.clear()
    counters["stats"]["unique_graphs"] = value
    if breaks:
        key = (
            reason
            or f"{DELIBERATE_BREAK}\n  Explanation: Skip calling function `<function F.forward at 0x7f>`"
        )
        counters["graph_break"][key] = breaks


def test_rank_zero_logs_the_graph_counts_once_after_the_second_step_with_compile_on(
    fresh_options, monkeypatch
):
    from types import SimpleNamespace

    fresh_options.load({"primus_diffusion_compile": {"enable": True}})
    eng, lines = _engine_and_log(monkeypatch)
    pm = SimpleNamespace(rank=0)
    _graphs_counter(1)
    eng._note_compile_graphs(pm)
    assert lines == []  # step 1 only remembers its count
    _graphs_counter(2, breaks=3)  # a recompile and three breaks between the two steps
    eng._note_compile_graphs(pm)
    assert len(lines) == 1
    assert "1 dynamo graph(s) after step 1, 2 after step 2, 3 graph break(s)" in lines[0]
    # the expectation: no change from step 1; a dense class one graph, a MoE block two around one break, one entry per block kind
    assert "expected: no change from step 1 (a rise is a recompile)" in lines[0]
    assert "a MoE block two graphs around one break (its eager MoE layer)" in lines[0]
    assert "each block kind of one class is an entry of its own" in lines[0]
    assert "one graph per compiled block class" not in lines[0]
    eng._note_compile_graphs(pm)
    eng._note_compile_graphs(pm)
    assert len(lines) == 1  # once per run


def _break_warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if "graph break(s) other than a MoE layer run eagerly" in r.getMessage()
    ]


def test_rank_zero_warns_once_about_a_graph_break_other_than_the_moe_layer(
    fresh_options, monkeypatch, caplog
):
    from types import SimpleNamespace

    fresh_options.load({"primus_diffusion_compile": {"enable": True}})
    eng, lines = _engine_and_log(monkeypatch)
    pm = SimpleNamespace(rank=0)
    with caplog.at_level("WARNING"):
        _graphs_counter(1)
        eng._note_compile_graphs(pm)
        _graphs_counter(
            1,
            breaks=2,
            reason="Call to `torch._dynamo.graph_break()`\n  Explanation: User-inserted graph break.",
        )
        eng._note_compile_graphs(pm)
        eng._note_compile_graphs(pm)
        eng._note_compile_graphs(pm)
    warned = _break_warnings(caplog)
    assert len(warned) == 1 and "Call to `torch._dynamo.graph_break()`" in warned[0], warned
    assert len(lines) == 1 and "2 graph break(s)" in lines[0]  # the count line is logged as before


def test_the_deliberate_break_and_other_ranks_raise_no_graph_break_warning(
    fresh_options, monkeypatch, caplog
):
    from types import SimpleNamespace

    fresh_options.load({"primus_diffusion_compile": {"enable": True}})
    eng, _ = _engine_and_log(monkeypatch)
    with caplog.at_level("WARNING"):
        _graphs_counter(1)
        eng._note_compile_graphs(SimpleNamespace(rank=0))
        _graphs_counter(1, breaks=3)  # the default reason is the deliberate one
        eng._note_compile_graphs(SimpleNamespace(rank=0))
    assert _break_warnings(caplog) == []
    eng2, _ = _engine_and_log(monkeypatch)
    with caplog.at_level("WARNING"):
        for _ in range(2):
            _graphs_counter(1, breaks=1, reason="Call to `torch._dynamo.graph_break()`\n  x")
            eng2._note_compile_graphs(SimpleNamespace(rank=1))
    assert _break_warnings(caplog) == []  # rank 0 only


def test_another_rank_than_zero_and_a_run_without_compile_log_nothing(fresh_options, monkeypatch):
    from types import SimpleNamespace

    fresh_options.load({"primus_diffusion_compile": {"enable": True}})
    eng, lines = _engine_and_log(monkeypatch)
    for _ in range(3):
        eng._note_compile_graphs(SimpleNamespace(rank=1))
    fresh_options.load({})
    eng, lines2 = _engine_and_log(monkeypatch)
    for _ in range(3):
        eng._note_compile_graphs(SimpleNamespace(rank=0))
    assert lines == [] and lines2 == []


# ---------------------------------------------------------------- the sequential first step of a compiled DualPipeV


def _virtual_engine(fresh_options, compile_on, overlap="threaded", schedule="dualpipev", steps=0):
    """A virtual-stage engine without a process group, a model or a schedule: only its options and step counter."""
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.distributed.pp import PpConfig
    from primus.backends.diffusion.diffusers.distributed.pp_virtual import (
        VirtualPipelineEngine,
    )

    components.load_all()
    fresh_options.load(
        {
            "primus_diffusion_compile": {"enable": compile_on},
            "primus_diffusion_pp": {"schedule": schedule, "virtual_stages": 2, "overlap": overlap},
        }
    )
    eng = VirtualPipelineEngine.__new__(VirtualPipelineEngine)
    eng.pp_config = PpConfig.from_options()
    eng._schedule_steps = steps
    return eng


class _FakeSchedule:
    def __init__(self):
        self.registered = []

    def register_custom_function(self, comp_type, fn):
        self.registered.append((comp_type, fn))


def test_a_compiled_threaded_dualpipev_runs_its_first_step_sequentially(fresh_options):
    eng = _virtual_engine(fresh_options, True)
    assert eng._threaded() and eng._first_step_sequential()
    schedule = _FakeSchedule()
    eng._register_overlap(schedule)
    assert (
        schedule.registered == [] and not eng._overlap_registered
    )  # step 1: torch's own sequential OVERLAP_F_B
    assert type(eng._schedule_scope()).__name__ == "nullcontext"  # and no overlap hooks in the graph
    eng._schedule_steps = 1  # a step ended
    assert not eng._first_step_sequential()
    eng._register_overlap(schedule)
    eng._register_overlap(schedule)  # once
    assert len(schedule.registered) == 1 and eng._overlap_registered
    from torch.distributed.pipelining.schedules import OVERLAP_F_B

    from primus.backends.diffusion.diffusers.distributed.pp_overlap import (
        overlap_callback,
    )

    assert schedule.registered[0] == (OVERLAP_F_B, overlap_callback)


def test_a_failed_first_step_is_followed_by_another_sequential_one(fresh_options):
    eng = _virtual_engine(fresh_options, True)
    schedule = _FakeSchedule()
    eng._register_overlap(schedule)  # the step raised before the counter moved: still step 1
    eng._register_overlap(schedule)
    assert schedule.registered == [] and eng._first_step_sequential()


def test_without_compile_the_threaded_overlap_registers_at_once(fresh_options):
    eng = _virtual_engine(fresh_options, False)
    assert eng._threaded() and not eng._first_step_sequential()
    schedule = _FakeSchedule()
    eng._register_overlap(schedule)
    assert len(schedule.registered) == 1


@pytest.mark.parametrize(
    "overlap,schedule", [("sequential", "dualpipev"), (None, "zbv")], ids=["sequential_dualpipev", "zbv"]
)
def test_only_the_threaded_overlap_has_a_first_step_rule(fresh_options, overlap, schedule):
    eng = _virtual_engine(fresh_options, True, overlap=overlap or "sequential", schedule=schedule)
    assert not eng._threaded() and not eng._first_step_sequential()
    other = _FakeSchedule()
    eng._register_overlap(other)
    assert other.registered == []  # nothing registered: torch's default is the sequential execution
