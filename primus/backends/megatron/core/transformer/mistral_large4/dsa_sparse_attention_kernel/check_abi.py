###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""K2 v0, written new: holds k2v0_abi.py to each built object's notes. usage: check_abi.py <dir with *.notes>"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k2v0_abi  # noqa: E402

ok = True
for name, spec in k2v0_abi.KERNELS.items():
    text = open(os.path.join(sys.argv[1], spec["file"].replace(".co", ".notes"))).read()
    got = [(int(o), int(s)) for o, s in re.findall(r"\.offset:\s+(\d+)\s+\.size:\s+(\d+)", text)]
    size = int(re.search(r"\.kernarg_segment_size:\s+(\d+)", text).group(1))
    sym = re.search(r"\.name:\s+(\S+)", text).group(1)
    want, want_size = k2v0_abi.entries(name)
    good = got == want and size == want_size and sym == spec["symbol"]
    print("K2V0_ABI %s entries=%d block_bytes=%d symbol=%s %s" % (name, len(got), size, sym, "OK" if good else "DIFFERS"))
    ok = ok and good
sys.exit(0 if ok else 1)
