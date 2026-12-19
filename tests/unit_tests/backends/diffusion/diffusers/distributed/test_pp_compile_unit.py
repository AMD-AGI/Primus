###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` under pipeline parallelism, single process: the scope of the stage-metadata dry runs, the refusals that stay
(CUDA-graph modes and backend, dynamic stage metadata, ``zbv`` / ``dualpipev``, the slice run, quantized linears) and the pass for
``1f1b``, ``gpipe`` and the interleaved 1F1B, the performance policy's compile default under PP and the graph-count log line. The
multi-process cases are ``test_pp_compile_cpu.py``."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    _eager_dry_run,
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


def _validate(pp_section=None, compile_section=None, pp=2, grad_accum=2, **kw):
    """``validate_pp`` with the components' options declared and the given sections loaded."""
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.distributed.pp import validate_pp

    components.load_all()
    sections = {"primus_diffusion_compile": {"enable": True, **(compile_section or {})}}
    if pp_section is not None:
        sections["primus_diffusion_pp"] = pp_section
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


@pytest.mark.parametrize("schedule", ["zbv", "dualpipev"])
def test_the_v_schedules_still_refuse_compile(fresh_options, schedule):
    with pytest.raises(
        ValueError,
        match=rf"primus_diffusion_pp.schedule: {schedule} is refused with primus_diffusion_compile.enable: true: "
        r"a compiled block's backward is one autograd node that torch's input / weight backward split cannot divide",
    ):
        _validate({"schedule": schedule, "virtual_stages": 2}, grad_accum=8)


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


def _resolved_compile(monkeypatch=None, default_on=None, pp=2, pp_section=None, compile_section=None):
    """The compile item the ``performance`` policy resolves for a pipeline run."""
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.perf import policy as pol

    components.load_all()
    if default_on is not None:
        monkeypatch.setattr(pol, "COMPILE_PP_DEFAULT_ON", default_on)
    sections = {
        "primus_diffusion_perf": {"policy": "performance"},
        "primus_diffusion_parallel": {"sharding": "zero3"},
    }
    if pp_section is not None:
        sections["primus_diffusion_pp"] = pp_section
    if compile_section is not None:
        sections["primus_diffusion_compile"] = compile_section
    options.load(sections)
    return pol.resolve(pol.Facts(fsdp=True, pp=pp, has_wrap_units=True), {}).items[pol.K_COMPILE]


def test_the_compile_default_under_pp_is_off_behind_a_constant(fresh_options):
    from primus.backends.diffusion.diffusers.perf import policy as pol

    assert pol.COMPILE_PP_DEFAULT_ON is False
    item = _resolved_compile()
    assert item.value is False and item.source == "pinned"
    assert "opt-in" in item.note and "COMPILE_PP_DEFAULT_ON" in item.note and "enable: true" in item.note


def test_an_explicit_compile_enable_under_pp_is_honoured_by_the_policy(fresh_options):
    item = _resolved_compile(compile_section={"enable": True})
    assert item.value is True and item.source == "explicit"


def test_flipping_the_constant_turns_the_default_on_for_one_chunk_and_interleaved_1f1b(
    fresh_options, monkeypatch
):
    for pp_section in (None, {"schedule": "gpipe"}, {"schedule": "1f1b", "virtual_stages": 2}):
        item = _resolved_compile(monkeypatch, True, pp_section=pp_section)
        assert item.value is True and item.source == "policy", (pp_section, item)
    assert (
        _resolved_compile(monkeypatch, True, pp=1).value is True
    )  # PP off: the generic default, untouched by the constant


@pytest.mark.parametrize(
    "pp_section,compile_section,why",
    [
        ({"schedule": "zbv", "virtual_stages": 2}, None, "schedule: zbv"),
        ({"schedule": "dualpipev", "virtual_stages": 2}, None, "schedule: dualpipev"),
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
    ids=["zbv", "dualpipev", "reduce-overhead", "max-autotune", "cudagraphs", "dynamic_metadata", "slice"],
)
def test_the_pp_compile_default_stays_pinned_off_for_what_the_pipeline_refuses(
    fresh_options, monkeypatch, pp_section, compile_section, why
):
    """With the constant flipped the policy must not inject a compile that setup would then refuse."""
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


def _graphs_counter(value, breaks=0):
    from torch._dynamo.utils import counters

    counters.clear()
    counters["stats"]["unique_graphs"] = value
    if breaks:
        counters["graph_break"]["a break"] = breaks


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
    eng._note_compile_graphs(pm)
    eng._note_compile_graphs(pm)
    assert len(lines) == 1  # once per run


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
