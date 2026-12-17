###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Sign-scheme step wiring of the FLUX trainer (sign_scheme_steps.py) with a recording stand-in for scheme2
(no GPU), plus source checks of the trainer call sites."""

import ast
import json
from pathlib import Path

from primus.backends.diffusion import sign_scheme_steps as sss

_DIFF = Path(sss.__file__).resolve().parent


class _S2:
    SCHEME, SEED = "s4", 7

    def __init__(self):
        self.calls = []
        self.prov = {"scheme": "s4", "seed": 7, "key_version": 3, "iteration": 12, "call": 40, "dseed": 99,
                     "dp_rank": 0, "tile": {"cluster": "1", "evict_safe": True}}

    def set_iteration(self, it):
        self.calls.append(("it", it))

    def set_dp_rank(self, r):
        self.calls.append(("dp", r))

    def provenance(self):
        return dict(self.prov)


def _on(monkeypatch, s2=None):
    monkeypatch.setenv("NUMBUG_SCHEME", "s4")
    monkeypatch.setenv("FLUX_MXFP8", "1")
    s2 = s2 or _S2()
    monkeypatch.setattr(sss, "_s2", lambda: s2)
    return s2


def _off(monkeypatch):
    for k in ("NUMBUG_SCHEME", "NUMBUG_S2", "FLUX_MXFP8"):
        monkeypatch.delenv(k, raising=False)


def test_disabled_without_scheme_or_mxfp8(monkeypatch, tmp_path):
    _off(monkeypatch)
    def no_import():
        raise AssertionError("scheme2 imported without a sign scheme")

    monkeypatch.setattr(sss, "_s2", no_import)
    assert sss.build(0) is None
    monkeypatch.setenv("NUMBUG_SCHEME", "s4")  # sign scheme, but no Primus-Turbo MXFP8 Linears
    assert sss.build(0) is None
    sss.save_provenance(str(tmp_path))
    assert list(tmp_path.iterdir()) == []
    assert sss.check_provenance(str(tmp_path), warn=lambda m: None) == []
    monkeypatch.delenv("NUMBUG_SCHEME")
    monkeypatch.setenv("NUMBUG_S2", "1")
    monkeypatch.setenv("FLUX_MXFP8", "1")
    assert sss.enabled() and sss.sign_scheme() == "s2"


def test_steps_eval_warmup_and_dp_rank(monkeypatch):
    s2 = _on(monkeypatch)
    logs = []
    steps = sss.build(3, log=logs.append)
    assert s2.calls == [("dp", 3)] and logs == []  # provenance logged on rank 0 only
    steps.warmup()
    steps.step_begin(101)  # resumed at global_step 100: step 101
    steps.eval_batch(101, 0)
    steps.eval_batch(101, 1)
    steps.step_begin(102)
    assert s2.calls[1:] == [("it", (1 << 41) + 2), ("it", 101), ("it", (1 << 40) + 101 * (1 << 20)),
                            ("it", (1 << 40) + 101 * (1 << 20) + 1), ("it", 102)]
    sss.build(0, log=logs.append)
    assert len(logs) == 1 and json.loads(logs[0].split(": ", 1)[1])["scheme"] == "s4"


def test_keys_match_numbug_flux():
    vals = {}
    for node in ast.parse((_DIFF / "numbug_flux.py").read_text()).body:
        t = node.targets[0] if isinstance(node, ast.Assign) else None
        if isinstance(t, ast.Name) and t.id in ("EVAL_KEY_BASE", "LAYERCHECK_KEY"):
            vals[t.id] = eval(compile(ast.Expression(node.value), "numbug_flux", "eval"))
    assert vals["EVAL_KEY_BASE"] == sss.EVAL_KEY_BASE
    # the warmup key is outside the eval range (steps < 2^20) and differs from the layer-check key
    assert sss.WARMUP_KEY >= sss.EVAL_KEY_BASE + (1 << 40) and sss.WARMUP_KEY != vals["LAYERCHECK_KEY"]


def test_checkpoint_provenance(monkeypatch, tmp_path):
    s2 = _on(monkeypatch)
    ck = tmp_path / "checkpoint-10"
    warns = []
    assert sss.check_provenance(str(ck), warns.append) == ["missing"] and len(warns) == 1
    sss.save_provenance(str(ck))
    assert json.loads((ck / sss.SIDECAR).read_text()) == s2.prov
    s2.prov.update(iteration=11, call=0, dseed=5, dp_rank=2)  # change every step / per rank: not compared
    warns.clear()
    assert sss.check_provenance(str(ck), warns.append) == [] and warns == []
    s2.prov.update(seed=8, tile={"cluster": "2", "evict_safe": False})
    assert sss.check_provenance(str(ck), warns.append) == ["seed", "tile"] and len(warns) == 2
    _off(monkeypatch)  # resumed without the sign scheme
    warns.clear()
    assert sss.check_provenance(str(ck), warns.append) == ["scheme"] and len(warns) == 1


def _calls_in(path, func):
    """(line, "obj.attr") of the attribute calls in function ``func`` of ``path``, in source order."""
    tree = ast.parse((_DIFF / path).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func)
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            v = n.func.value
            obj = v.attr if isinstance(v, ast.Attribute) else getattr(v, "id", "")
            out.append((n.lineno, f"{obj}.{n.func.attr}"))
    return [c for _, c in sorted(out)]


def test_trainer_call_sites():
    tr = _calls_in("trainers/base.py", "train")
    assert "_sss.build" in tr
    assert tr.index("_sss.build") < tr.index("self._mlperf_warmup")  # DP rank before the warmup GEMMs
    assert tr.index("_sss.step_begin") < tr.index("_nb.step_begin")  # ours first: numbug repeats it
    ev = _calls_in("trainers/base.py", "validate_loss")
    assert ev.index("_sss.eval_batch") < ev.index("_nb.eval_batch") < ev.index("self.compute_loss")
    wu = _calls_in("trainers/base.py", "_mlperf_warmup")
    assert wu.index("_sss.warmup") < wu.index("self.compute_loss")
    fin = _calls_in("trainers/fsdp2.py", "_finalize_checkpoint")
    assert "sign_scheme_steps.save_provenance" in fin
    assert "sign_scheme_steps.check_provenance" in _calls_in("trainers/fsdp2.py", "_load_checkpoint")
