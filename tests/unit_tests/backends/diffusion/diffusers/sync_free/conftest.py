###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Isolation for the sync-free tests: no default-device mode left over from another test.

``SyncCensus`` counts the calls of a few patched tensor methods (``item``, ``tolist``, ``cpu``, ``to``). ``torch.set_default_device``
installs a ``DeviceContext`` function mode that stays on torch's mode stack until ``set_default_device(None)``; while a mode is
active, torch calls a patched method a second time from the mode, and every count doubles. A test elsewhere in the repository that sets
the default device and restores it with ``set_default_device("cpu")`` (which installs a mode for ``cpu``, it does not remove one)
leaves the mode behind for the rest of the process, or of the pytest-xdist worker that ran it.
"""

import pytest
import torch


@pytest.fixture(autouse=True)
def _no_leaked_default_device_mode():
    """Remove a default-device mode before each test and restore nothing (restoring would re-install the leak).

    ``set_default_device(None)`` does nothing when no mode is installed, so no detection is needed: ``torch.get_default_device()``
    reads ``cpu`` with and without the mode and cannot tell them apart.
    """
    torch.set_default_device(None)
    yield
