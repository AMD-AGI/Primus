###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Bit-for-bit comparison of two tensors, for self-checks that must not round."""

from typing import Optional

import torch

_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def first_difference(a: torch.Tensor, b: torch.Tensor) -> Optional[int]:
    """Flat index of the first element whose bits differ, or None when the two are bit-identical.

    Tensors of different shape or dtype differ at 0. NaNs with the same bits are equal here,
    and +0.0 and -0.0 are not: the comparison is on the integer view of each element.
    """
    if a.shape != b.shape or a.dtype != b.dtype:
        return 0
    view = _INT_VIEW[a.element_size()]
    ia, ib = a.contiguous().view(view).reshape(-1), b.contiguous().view(view).reshape(-1)
    if torch.equal(ia, ib):
        return None
    return int((ia != ib).nonzero()[0].item())
