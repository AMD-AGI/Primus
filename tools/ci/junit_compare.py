###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Compares the test cases and outcomes of two sets of JUnit reports (validation of the GPU lanes).

    junit_compare.py <old dir> <new dir> [--elsewhere <dir>]

Lists the tests only one side ran, and the tests whose outcome changed. With --elsewhere (the MI300X
job's reports), a test only the old side ran counts as moved when the other job runs it.
"""

import argparse
import collections
import glob
import os
import xml.etree.ElementTree as ET


def load(directory):
    tests = {}
    for path in sorted(glob.glob(os.path.join(directory, "**", "*.xml"), recursive=True)):
        for case in ET.parse(path).getroot().iter("testcase"):
            outcome = "passed"
            for tag in ("failure", "error", "skipped"):
                if case.find(tag) is not None:
                    outcome = tag
            tests[f"{case.get('classname')}::{case.get('name')}"] = outcome
    return tests


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--elsewhere")
    args = parser.parse_args()
    old, new = load(args.old), load(args.new)
    elsewhere = load(args.elsewhere) if args.elsewhere else {}
    print(f"## JUnit comparison: {len(old)} old, {len(new)} new test cases\n")
    for name, tests in (("old", old), ("new", new)):
        print(f"- {name}: {dict(collections.Counter(tests.values()))}")
    gone = sorted(set(old) - set(new))
    moved = [t for t in gone if t in elsewhere]
    print(f"\n### Only in old: {len(gone)} ({len(moved)} run by the other job)\n")
    by_module = collections.Counter(
        t.rsplit("::", 1)[0].rsplit(".", 1)[0] for t in gone if t not in elsewhere
    )
    if by_module:
        print("Not run anywhere else, by class or module:\n")
        for module, n in by_module.most_common():
            print(f"- {module}: {n}")
    added = sorted(set(new) - set(old))
    print(f"\n### Only in new: {len(added)}\n")
    for t in added[:50]:
        print(f"- {t} ({new[t]})")
    changed = sorted(t for t in set(old) & set(new) if old[t] != new[t])
    print(f"\n### Outcome changed: {len(changed)}\n")
    for t in changed:
        print(f"- {t}: {old[t]} -> {new[t]}")


if __name__ == "__main__":
    main()
