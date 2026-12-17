###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Sign-scheme step wiring (sign_scheme_patches.py) with a recording stand-in for scheme2 (no GPU,
no Megatron)."""

import types

from primus.backends.megatron.patches import sign_scheme_patches as ssp


class _S2:
    SCHEME, SEED = "s4", 7

    def __init__(self):
        self.calls = []

    def set_iteration(self, it):
        self.calls.append(("it", it))

    def set_dp_rank(self, r):
        self.calls.append(("dp", r))

    def provenance(self):
        return {"scheme": self.SCHEME, "seed": self.SEED}


def _wrapped(curr=None):
    s2, seen = _S2(), []

    def train_step(*a, iteration=None, **kw):
        seen.append(("train", iteration, s2.calls[-1]))
        return "ret"

    def evaluate(*a, **kw):
        seen.append(("eval", s2.calls[-1]))
        return "eval-ret"

    args = types.SimpleNamespace(curr_iteration=curr)
    ts, ev = ssp.wrap_train_step_and_evaluate(
        train_step, evaluate, s2, get_iteration=lambda: args.curr_iteration, get_dp_rank=lambda: 3
    )
    return s2, seen, ts, ev, args


def test_train_steps_eval_and_dp_rank(monkeypatch):
    monkeypatch.setattr(ssp, "log_rank_0", lambda *a, **k: None)
    s2, seen, ts, ev, _ = _wrapped()
    assert ev() == "eval-ret"  # eval before the first step: next step 0
    assert ts("fsf", "it", iteration=100) == "ret"  # resumed at step 100
    ts("fsf", "it", iteration=101)
    ev("a", data_iterator=None)
    assert s2.calls == [("it", -2_000_000), ("dp", 3), ("it", 100), ("it", 101), ("it", -2_000_102)]
    assert seen == [
        ("eval", ("it", -2_000_000)),
        ("train", 100, ("it", 100)),
        ("train", 101, ("it", 101)),
        ("eval", ("it", -2_000_102)),
    ]


def test_iteration_from_args_when_not_passed(monkeypatch):
    monkeypatch.setattr(ssp, "log_rank_0", lambda *a, **k: None)
    s2, seen, ts, _, args = _wrapped(curr=5)
    ts("fsf")
    args.curr_iteration = 6
    ts("fsf")
    assert [c for c in s2.calls if c[0] == "it"] == [("it", 5), ("it", 6)]
    assert [s[1] for s in seen] == [None, None]  # iteration passed through unchanged


def test_enabled_only_with_a_scheme_and_without_numbug_out(monkeypatch):
    for k in ("NUMBUG_SCHEME", "NUMBUG_S2", "NUMBUG_OUT"):
        monkeypatch.delenv(k, raising=False)
    assert not ssp._enabled(None)
    monkeypatch.setenv("NUMBUG_SCHEME", "s4")
    assert ssp._enabled(None)
    monkeypatch.setenv("NUMBUG_OUT", "/tmp/x")  # numbug_patches makes the same calls itself
    assert not ssp._enabled(None)
    monkeypatch.delenv("NUMBUG_OUT")
    monkeypatch.delenv("NUMBUG_SCHEME")
    monkeypatch.setenv("NUMBUG_S2", "1")
    assert ssp.sign_scheme() == "s2" and ssp._enabled(None)
