###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A stand-in for torch's symmetric-memory pool on CPU (gloo), for the ``zero1_flat`` copy-engine all-gather.

Replaces, for the duration of :meth:`FakeSymm.install`: ``symm_mem.set_backend``, ``symm_mem.get_mem_pool``,
``symm_mem.rendezvous``, ``torch.cuda.use_mem_pool`` (a context that only marks "inside the pool"), ``torch.zeros`` (a
pass-through that remembers the buffers created inside the pool) and ``sdma_all_gather.prepare_groups`` (a second gloo
group with the ranks of the data-parallel group in place of the zero-CTA RCCL twin). The all-gather itself is the real
gloo ``all_gather_into_tensor``; the rendezvous refuses a buffer that did not come from the pool, as the real one does.
"""

import contextlib
from unittest import mock

import torch
import torch.distributed as dist
from torch.distributed import _symmetric_memory as symm_mem

from primus.backends.diffusion.diffusers.distributed import sdma_all_gather


class FakeSymm:
    def __init__(self):
        self.backend_calls = []
        self.pool = object()
        self.pooled = set()  #: data pointers of the buffers created inside ``use_mem_pool``
        self.rendezvoused = []  #: ``(data_ptr, numel, group_name)`` in call order
        self.twin_groups = {}  #: ranks of the data-parallel group -> ``(twin group, spans_nodes)``
        self._inside = 0

    @contextlib.contextmanager
    def install(self):
        fake = self
        real_zeros = torch.zeros

        def zeros(*args, **kwargs):
            out = real_zeros(*args, **kwargs)
            if fake._inside:
                fake.pooled.add(out.data_ptr())
            return out

        @contextlib.contextmanager
        def use_mem_pool(pool):
            assert pool is fake.pool, "allocated from a pool that is not the symmetric one"
            fake._inside += 1
            try:
                yield
            finally:
                fake._inside -= 1

        def rendezvous(tensor, group):
            assert (
                tensor.data_ptr() in fake.pooled
            ), "rendezvous of a buffer that is not from the symmetric pool"
            fake.rendezvoused.append((tensor.data_ptr(), tensor.numel(), group))
            return ("handle", tensor.data_ptr())

        def prepare_groups(dp_group):
            ranks = tuple(dist.get_process_group_ranks(dp_group))
            if ranks not in fake.twin_groups:
                twin = dist.new_group(list(ranks), backend="gloo", group_desc="FAKE_RCCL_SDMA_TWIN")
                fake.twin_groups[ranks] = (twin, False)
            return fake.twin_groups[ranks]

        with (
            mock.patch.object(symm_mem, "set_backend", lambda name: fake.backend_calls.append(name)),
            mock.patch.object(symm_mem, "get_mem_pool", lambda device: fake.pool),
            mock.patch.object(symm_mem, "rendezvous", rendezvous),
            mock.patch.object(torch.cuda, "use_mem_pool", use_mem_pool),
            mock.patch.object(torch, "zeros", zeros),
            mock.patch.object(sdma_all_gather, "prepare_groups", prepare_groups),
        ):
            yield self

    def twin(self, dp_group):
        return self.twin_groups[tuple(dist.get_process_group_ranks(dp_group))][0]
