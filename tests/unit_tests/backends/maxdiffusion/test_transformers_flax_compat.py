###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""transformers_flax_compat shim: import machinery (fake packages, no JAX) and real tiny CLIP/T5 models.

The shim edits ``sys.meta_path`` and the ``transformers`` module, so every case runs in its own interpreter.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SHIMS = ROOT / "primus" / "backends" / "maxdiffusion" / "_shims"

# Like transformers 5: replaces itself in sys.modules with a module subclass that has its own __getattr__.
_FAKE_TRANSFORMERS = """
import sys, types
class _LazyModule(types.ModuleType):
    def __getattr__(self, name):
        if name == "CLIPTokenizer":
            return "tokenizer"
        raise AttributeError(name)
_m = _LazyModule(__name__)
_m.__spec__, _m.__path__, _m.__file__ = __spec__, __path__, __file__
sys.modules[__name__] = _m
"""

_FAKE_HUB = """
def hf_hub_download(repo_id, filename, token=None, revision=None):
    return repo_id, filename, token, revision
def snapshot_download(repo_id, token=None):
    return repo_id, token
"""


def _run(code, *paths):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths)), "JAX_PLATFORMS": "cpu"}
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], env=env, cwd=ROOT, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def fake_site(tmp_path):
    def make(transformers_version="5.25.0"):
        files = {
            "transformers/__init__.py": _FAKE_TRANSFORMERS,
            f"transformers-{transformers_version}.dist-info/METADATA": (
                f"Metadata-Version: 2.1\nName: transformers\nVersion: {transformers_version}\n"
            ),
            "huggingface_hub/__init__.py": _FAKE_HUB,
            "maxdiffusion/__init__.py": "",
            "maxdiffusion/loader.py": "from huggingface_hub import hf_hub_download, snapshot_download\n",
        }
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return tmp_path

    return make


def test_noop_on_transformers_4(fake_site):
    _run(
        """
        import sys, transformers_flax_compat as c
        before = list(sys.meta_path)
        assert c.install() is False and not c.is_installed()
        assert sys.meta_path == before
        """,
        fake_site("4.57.3"),
        SHIMS,
    )


@pytest.mark.parametrize("transformers_first", [True, False])
def test_flax_names_without_jax_look_missing(fake_site, transformers_first):
    _run(
        f"""
        import sys
        sys.modules["jax"] = sys.modules["flax"] = None  # not installed
        if {transformers_first}:
            import transformers
        import transformers_flax_compat as c
        assert c.install() and c.install()
        import transformers
        assert transformers.CLIPTokenizer == "tokenizer"  # own lazy names still resolve
        assert not hasattr(transformers, "FlaxCLIPTextModel")
        assert getattr(transformers, "FlaxT5EncoderModel", None) is None
        assert not hasattr(transformers, "NoSuchName")
        """,
        fake_site(),
        SHIMS,
    )


def test_second_copy_and_reload_share_one_finder(fake_site):
    _run(
        f"""
        import importlib, importlib.util, sys
        import transformers_flax_compat as c
        assert c.install()
        spec = importlib.util.spec_from_file_location("other_copy", {str(SHIMS / "transformers_flax_compat" / "__init__.py")!r})
        other = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(other)
        assert other.install() and importlib.reload(c).install()
        assert sum(hasattr(f, "_transformers_flax_compat_finder") for f in sys.meta_path) == 1
        import transformers  # used to recurse forever with two finders
        """,
        fake_site(),
        SHIMS,
    )


def test_maxdiffusion_hub_calls_drop_removed_kwargs(fake_site):
    _run(
        """
        import transformers_flax_compat as c
        c.install()
        import huggingface_hub
        from maxdiffusion import loader
        old = dict(use_auth_token="tok", resume_download=False, proxies=None)
        assert loader.hf_hub_download("r", filename="f", revision="main", **old) == ("r", "f", "tok", "main")
        assert loader.snapshot_download("r", **old) == ("r", "tok")
        assert loader.hf_hub_download("r", "f", token="new", use_auth_token=None) == ("r", "f", "new", None)
        assert not hasattr(huggingface_hub.hf_hub_download, "__wrapped__")  # the library itself is untouched
        """,
        fake_site(),
        SHIMS,
    )


def _has_real_stack():
    try:
        major = int(version("transformers").split(".", 1)[0])
    except (PackageNotFoundError, ValueError):
        return False
    return major >= 5 and all(importlib.util.find_spec(name) for name in ("jax", "flax"))


@pytest.mark.skipif(not _has_real_stack(), reason="needs transformers>=5, JAX and Flax")
def test_real_models_forward_jit_and_round_trip(tmp_path):
    _run(
        f"""
        import jax, numpy as np
        import transformers_flax_compat as c
        assert c.install()
        import transformers
        from transformers import CLIPTextConfig, FlaxCLIPTextModel, FlaxPreTrainedModel, FlaxT5EncoderModel, T5Config
        from transformers import FlaxT5ForConditionalGeneration
        import transformers.models.clip.modeling_flax_clip as alias
        import transformers_flax_compat.models.clip.modeling_flax_clip as vendored

        assert alias is vendored and alias.FlaxCLIPTextModel is FlaxCLIPTextModel
        assert vendored.__spec__.name == vendored.__name__

        ids = np.array([[0, 5, 9, 2]])
        clip = FlaxCLIPTextModel(CLIPTextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            max_position_embeddings=8, eos_token_id=2, bos_token_id=0, pad_token_id=1))
        assert isinstance(clip, FlaxPreTrainedModel)
        out = clip(ids).last_hidden_state
        jitted = jax.jit(lambda p: clip(ids, params=p).last_hidden_state)(clip.params)
        np.testing.assert_allclose(out, jitted, atol=1e-5)
        assert len(clip(ids, output_hidden_states=True, output_attentions=True, return_dict=False)) == 4

        clip.save_pretrained({str(tmp_path)!r})
        again = FlaxCLIPTextModel.from_pretrained({str(tmp_path)!r})
        np.testing.assert_array_equal(out, again(ids).last_hidden_state)
        try:
            clip.save_pretrained({str(tmp_path)!r}, push_to_hub=True)
        except NotImplementedError:
            pass
        else:
            raise AssertionError("push_to_hub should be refused")

        cfg = T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=2, num_heads=2, decoder_start_token_id=0)
        assert FlaxT5EncoderModel(cfg)(ids).last_hidden_state.shape == (1, 4, 16)
        assert not FlaxT5ForConditionalGeneration.can_generate()
        """,
        SHIMS,
    )


@pytest.mark.skipif(not _has_real_stack(), reason="needs transformers>=5, JAX and Flax")
def test_from_pretrained_mismatched_sizes(tmp_path):
    """Flax, safetensors format="pt" and sharded PyTorch checkpoints with a resized embedding."""
    _run(
        f"""
        import importlib.util, json, os
        import jax, numpy as np
        from flax.traverse_util import flatten_dict
        from safetensors.flax import save_file
        import transformers_flax_compat as c
        assert c.install()
        from transformers import CLIPTextConfig, FlaxCLIPTextModel

        def config(vocab_size):
            return CLIPTextConfig(
                vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                max_position_embeddings=8, eos_token_id=2, bos_token_id=0, pad_token_id=1)

        saved = FlaxCLIPTextModel(config(32), seed=1)
        root = {str(tmp_path)!r}
        saved.save_pretrained(root + "/flax")
        saved.config.save_pretrained(root + "/pt")
        names = {{"embedding": "weight", "scale": "weight", "kernel": "weight"}}
        tensors = {{
            ".".join(k[:-1] + (names.get(k[-1], k[-1]),)): v.T if k[-1] == "kernel" else v
            for k, v in flatten_dict(saved.params).items()
        }}
        save_file({{k: np.array(v) for k, v in tensors.items()}}, root + "/pt/model.safetensors", {{"format": "pt"}})
        cases = [("flax", {{}}), ("pt", {{}})]
        if importlib.util.find_spec("torch"):
            import torch
            saved.config.save_pretrained(root + "/sharded")
            tensors = {{k: torch.from_numpy(np.array(v)) for k, v in tensors.items()}}
            torch.save(tensors, root + "/sharded/shard.bin")
            with open(root + "/sharded/pytorch_model.bin.index.json", "w") as f:
                json.dump({{"metadata": {{}}, "weight_map": dict.fromkeys(tensors, "shard.bin")}}, f)
            cases.append(("sharded", {{"from_pt": True}}))

        ids = np.array([[0, 5, 9, 2]])
        old = flatten_dict(saved.params)
        for name, kwargs in cases:
            load = lambda size, **kw: FlaxCLIPTextModel.from_pretrained(
                f"{{root}}/{{name}}", config=config(size), **kwargs, **kw)
            try:
                load(40)
            except ValueError:
                pass
            else:
                raise AssertionError(name + ": a mismatch must raise by default")

            eager = load(40, ignore_mismatched_sizes=True)
            lazy, params = load(40, ignore_mismatched_sizes=True, _do_init=False)
            assert all(isinstance(x, (jax.Array, np.ndarray)) for x in jax.tree_util.tree_leaves(params))
            assert lazy.required_params - set(flatten_dict(params)) == lazy._missing_keys != set()
            full = lazy.init_weights(jax.random.PRNGKey(0), (1, 4), params)
            for got in (eager.params, dict(full)):
                got = flatten_dict(got)
                assert got.keys() == old.keys()
                changed = [k for k in old if got[k].shape != old[k].shape]
                assert [k[-2] for k in changed] == ["token_embedding"] and got[changed[0]].shape == (40, 16)
                for k in old.keys() - set(changed):
                    np.testing.assert_array_equal(got[k], old[k])
            assert lazy(ids, params=full).last_hidden_state.shape == (1, 4, 16)

            # The next model of the same class must not inherit the missing keys.
            lazy, params = load(32, _do_init=False)
            assert lazy._missing_keys == set()
            np.testing.assert_allclose(
                lazy(ids, params=params).last_hidden_state, saved(ids).last_hidden_state, atol=1e-5)
        """,
        SHIMS,
    )


@pytest.mark.skipif(not _has_real_stack(), reason="needs transformers>=5, JAX and Flax")
def test_from_pretrained_pins_one_commit(tmp_path):
    """The branch moves right after the config is read: the weights must still come from the first commit."""
    _run(
        f"""
        import os
        from pathlib import Path
        cache = Path({str(tmp_path)!r})
        os.environ["HF_HUB_CACHE"], os.environ["HF_HUB_OFFLINE"] = str(cache), "1"
        import numpy as np
        import transformers_flax_compat as c
        assert c.install()
        from transformers import CLIPTextConfig, FlaxCLIPTextModel

        repo = cache / "models--org--clip"
        ref = repo / "refs" / "main"
        ref.parent.mkdir(parents=True)
        cfg = CLIPTextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=8, eos_token_id=2, bos_token_id=0, pad_token_id=1)
        old, new = "a" * 40, "b" * 40
        models = {{}}
        for seed, commit in enumerate((old, new)):
            models[commit] = FlaxCLIPTextModel(cfg, seed=seed)
            models[commit].save_pretrained(repo / "snapshots" / commit)
        ref.write_text(old)

        class MovingConfig(CLIPTextConfig):
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                result = CLIPTextConfig.from_pretrained(*args, **kwargs)
                ref.write_text(new)
                return result

        class Model(FlaxCLIPTextModel):
            config_class = MovingConfig

        def same(a, b):
            ids = np.array([[0, 5, 9, 2]])
            return np.allclose(a(ids).last_hidden_state, b(ids).last_hidden_state, atol=1e-5)

        assert same(Model.from_pretrained("org/clip"), models[old])
        assert same(Model.from_pretrained("org/clip"), models[new])
        assert same(Model.from_pretrained("org/clip", _commit_hash=old), models[old])

        # A config from another repo is read at that repo's own commit, not at the weights' commit.
        other = cache / "models--org--config"
        (other / "refs").mkdir(parents=True)
        (other / "refs" / "main").write_text("c" * 40)
        cfg.save_pretrained(other / "snapshots" / ("c" * 40))
        for kwargs in ({{}}, {{"_commit_hash": old}}):
            loaded = FlaxCLIPTextModel.from_pretrained("org/clip", config="org/config", **kwargs)
            assert same(loaded, models[old if kwargs else new])
        """,
        SHIMS,
    )


@pytest.mark.skipif(not _has_real_stack(), reason="needs transformers>=5, JAX and Flax")
def test_save_pretrained_replaces_an_older_format(tmp_path):
    """Every format saved over every other one: the load must return the weights saved last."""
    _run(
        f"""
        import itertools, os
        import numpy as np
        import transformers_flax_compat as c
        assert c.install()
        from transformers import CLIPTextConfig, FlaxCLIPTextModel

        cfg = CLIPTextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=8, eos_token_id=2, bos_token_id=0, pad_token_id=1)
        first, second = FlaxCLIPTextModel(cfg, seed=1), FlaxCLIPTextModel(cfg, seed=2)
        ids = np.array([[0, 5, 9, 2]])
        formats = [
            {{}}, {{"max_shard_size": "2KB"}}, {{"safe_serialization": True}},
            {{"safe_serialization": True, "max_shard_size": "2KB"}}]
        for i, (a, b) in enumerate(itertools.product(formats, formats)):
            folder = os.path.join({str(tmp_path)!r}, str(i))
            first.save_pretrained(folder, **a)
            others = ["model_index.json", "modeling_custom.py", "model.py", "flax_model_notes.txt", "pytorch_model.bin"]
            for name in others:
                open(os.path.join(folder, name), "w").close()
            second.save_pretrained(folder, **b)
            got = FlaxCLIPTextModel.from_pretrained(folder)(ids).last_hidden_state
            np.testing.assert_allclose(got, second(ids).last_hidden_state, atol=1e-5, err_msg=f"{{a}} then {{b}}")
            assert set(others) <= set(os.listdir(folder))
        """,
        SHIMS,
    )
