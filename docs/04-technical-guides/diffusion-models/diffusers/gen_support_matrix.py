###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Generate the capability table of ``support_matrix.md`` from the model registry, so it cannot drift.

    python docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py            # rewrite the generated block in support_matrix.md
    python docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py --check    # exit 1 when the committed block is stale

The block sits between the BEGIN / END markers in ``support_matrix.md``; text outside it is hand-written. One row per
in-tree model name (plugins are never listed), one column per ``Capabilities`` field (a field added to the dataclass appears as a new column).
A cell is ``yes`` when the model declares it and ``-`` when it does not (the ``mx_formats`` cell lists the MX formats the
model declares, ``all`` when ``mx`` carries no allow-list): a declaration is a promise that the config
validator accepts the request, not a performance or convergence claim (see the evidence section of the page).
Run it from the repository root, with the diffusers pins importable.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

BEGIN = "<!-- BEGIN GENERATED: capabilities (docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py) -->"
END = "<!-- END GENERATED: capabilities -->"
TARGET = Path(__file__).resolve().parent / "support_matrix.md"


def _cell(value, has_ep: bool, name: str) -> str:
    """``yes`` / ``-`` for a flag; the router names for ``ep_routers`` (only meaningful when ``ep`` is declared)."""
    if isinstance(value, tuple):
        return ", ".join(value) if has_ep and value else "-"
    return "yes" if value else "-"


def render() -> str:
    """The generated block (markers included), from the live registry."""
    from primus.backends.diffusion.diffusers import components, models, registry
    from primus.backends.diffusion.diffusers.interface import (
        INTERFACE_VERSION,
        Capabilities,
        declared_mx_formats,
    )

    components.load_all(strict=True)
    models.load_all(strict=True, plugins=False)  # in-tree models only: the matrix must not depend on installs
    fields = [f.name for f in dataclasses.fields(Capabilities)]

    def cell(caps, name: str) -> str:
        if name == "mx_formats":
            return (
                "-"
                if not caps.mx
                else "all" if caps.mx_formats is None else ", ".join(declared_mx_formats(caps))
            )
        return _cell(getattr(caps, name), getattr(caps, "ep", False), name)

    lines = [
        BEGIN,
        "",
        f"Model interface version {INTERFACE_VERSION}. Rows: `model.name` in a config; the diffusers class is the stock "
        "class each Primus class extends.",
        "",
        "| `model.name` | Primus class | diffusers class | " + " | ".join(f"`{n}`" for n in fields) + " |",
        "|---|---|---|" + "---|" * len(fields),
    ]
    in_tree = models.__name__ + "."
    for name in registry.registered_names():
        reg = registry.get_by_name(name)
        if not reg.primus_cls.__module__.startswith(in_tree):
            continue  # a plugin model registered in this process
        caps = reg.primus_cls.capabilities
        cells = " | ".join(cell(caps, n) for n in fields)
        lines.append(f"| `{name}` | `{reg.primus_cls.__name__}` | `{reg.diffusers_cls.__name__}` | {cells} |")
    lines += ["", END]
    return "\n".join(lines)


def splice(text: str, block: str) -> str:
    if BEGIN not in text or END not in text:
        raise SystemExit(f"{TARGET.name}: the BEGIN / END markers are missing")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return head + block + tail


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="exit 1 when the committed block differs")
    args = p.parse_args(argv)
    current = TARGET.read_text()
    updated = splice(current, render())
    if args.check:
        if updated != current:
            print(
                f"{TARGET} is stale: run python docs/04-technical-guides/diffusion-models/diffusers/gen_support_matrix.py",
                file=sys.stderr,
            )
            return 1
        return 0
    TARGET.write_text(updated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
