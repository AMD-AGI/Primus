###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Preference pairs for the ``dpo`` objective, from two latent datasets of the same prompts.

``PreferencePairSource`` walks a *chosen* and a *rejected* source in lockstep and merges each pair of batches into
one DPO batch: ``latents``/``conditioning`` from the chosen side, ``rejected_latents`` and (when its conditioning
differs) ``rejected_conditioning`` from the rejected side. The two sources must give the same batches: the
same files in the same order (both datasets index the same prompts and are read with the same
``primus_diffusion_data`` settings, which fixes the shuffle). That is checked on every batch (bucket shape and
prompts), so a misaligned pair of datasets stops the run at the first bad batch instead of training on mismatched
preferences. Position and exact resume are the two sources' own, saved together.

At construction (``build_preference_pairs``) the two datasets must have the same number of samples, the same shape
per sample and the same ``.meta`` file name per sample, so a shorter or reordered rejected dataset fails before the
first step.

Config: ``data.source: preference_pairs``, ``data.path`` (chosen) and ``data.rejected_path`` (rejected).
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Mapping


class PairMismatch(ValueError):
    """The chosen and rejected batches do not belong together."""


def check_aligned(chosen: Any, rejected: Any) -> None:
    """Fail at construction (not at the end of an epoch) unless the two datasets list the same samples: the same
    number, the same shape per sample and the same ``.meta`` file name per sample (the pair key: chosen and rejected
    cache files of one prompt carry the same name in their own dataset). Sources without a ``LatentIndex`` skip it.
    """
    import numpy as np

    ci, ri = getattr(chosen, "index", None), getattr(rejected, "index", None)
    if ci is None or ri is None:
        return
    if len(ci) != len(ri):
        raise PairMismatch(
            f"the chosen dataset has {len(ci)} samples and the rejected one {len(ri)}: they must pair one to one"
        )
    cs, rs = np.asarray(ci.table)[ci.shape_ids], np.asarray(ri.table)[ri.shape_ids]
    if not np.array_equal(cs, rs):
        bad = int(np.flatnonzero((cs != rs).any(axis=1))[0])
        raise PairMismatch(
            f"chosen and rejected sample {bad} differ in shape: {tuple(cs[bad])} vs {tuple(rs[bad])}"
        )
    if not np.array_equal(ci.names, ri.names):
        first = int(np.flatnonzero(ci.names != ri.names)[0])
        raise PairMismatch(
            f"chosen and rejected datasets list different files (sample {first}: {ci.names[first]!r} vs "
            f"{ri.names[first]!r}); the two datasets must contain the same cache file names in the same order"
        )


def _same_pair(chosen: Mapping[str, Any], rejected: Mapping[str, Any], n: int) -> None:
    if "prompts" not in chosen or "prompts" not in rejected:
        raise PairMismatch(f"preference pair {n}: a batch has no 'prompts' to verify the pairing with")
    if chosen.get("bucket") != rejected.get("bucket"):
        raise PairMismatch(
            f"preference pair {n}: chosen bucket {chosen.get('bucket')} differs from rejected {rejected.get('bucket')}"
        )
    if chosen.get("prompts") != rejected.get("prompts"):
        raise PairMismatch(
            f"preference pair {n}: chosen prompts {chosen.get('prompts')} differ from rejected "
            f"{rejected.get('prompts')}; the two datasets must list the same prompts in the same order"
        )
    if tuple(chosen["latents"].shape) != tuple(rejected["latents"].shape):
        raise PairMismatch(
            f"preference pair {n}: chosen latents {tuple(chosen['latents'].shape)} and rejected "
            f"{tuple(rejected['latents'].shape)} differ in shape"
        )


def _same_tensors(a: Any, b: Any) -> bool:
    import torch

    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and bool(torch.equal(a, b))
    if isinstance(a, Mapping):
        return isinstance(b, Mapping) and a.keys() == b.keys() and all(_same_tensors(a[k], b[k]) for k in a)
    return a == b


class PreferencePairSource:
    provides_pairs = True

    def __init__(self, chosen: Any, rejected: Any):
        self.chosen, self.rejected = chosen, rejected
        self.pairs = 0

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        ic, ir = iter(self.chosen), iter(self.rejected)
        for c in ic:
            try:
                r = next(ir)
            except StopIteration:
                raise PairMismatch("the rejected dataset has fewer batches than the chosen one") from None
            self.pairs += 1
            _same_pair(c, r, self.pairs)
            batch = dict(c)
            batch["rejected_latents"] = r["latents"]
            if not _same_tensors(c["conditioning"], r["conditioning"]):
                batch["rejected_conditioning"] = r["conditioning"]
            yield batch

    def __len__(self) -> int:
        return len(self.chosen)

    # position: the two sources' own states, saved together
    def state_dict(self) -> Dict[str, Any]:
        return {"chosen": self.chosen.state_dict(), "rejected": self.rejected.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.chosen.load_state_dict(state["chosen"])
        self.rejected.load_state_dict(state["rejected"])

    def skip(self, n: int) -> int:
        a = self.chosen.skip(n)
        b = self.rejected.skip(n)
        if a != b:
            raise PairMismatch(f"the datasets could skip {a} and {b} batches: they differ in length")
        return a

    def close(self) -> None:
        for s in (self.chosen, self.rejected):
            if hasattr(s, "close"):
                s.close()
