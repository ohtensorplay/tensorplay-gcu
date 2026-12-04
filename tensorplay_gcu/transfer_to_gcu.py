"""Source rewriting that moves accelerator-placement calls onto ``gcu``.

``transfer_to_gcu`` takes ordinary Python source, replaces the placement
spelling and inserts the backend import, so a program written for another
accelerator can run on GCU without editing each call site.
"""

from __future__ import annotations

import ast
import re

__all__ = ["transfer_to_gcu", "transfer_to_gcu_file", "transfer_to_gcu_module"]

_PLACEMENT = re.compile(
    r"(?P<prefix>\.(?:cuda|to)\s*\(\s*)(?P<quote>['\"])(?P<device>cuda)(?P<suffix>[^'\"]*)(?P=quote)"
)
def transfer_to_gcu(source: str) -> str:
    """Return ``source`` with accelerator placement redirected to ``gcu``."""
    source = _PLACEMENT.sub(
        lambda m: f"{m.group('prefix')}{m.group('quote')}gcu{m.group('suffix')}{m.group('quote')}",
        source,
    )
    source = source.replace(".cuda()", ".gcu()")
    source = re.sub(
        r"(\bdevice\s*=\s*)(['\"])cuda((?::\d+)|(?:\d*))(['\"])",
        lambda m: f"{m.group(1)}{m.group(2)}gcu{m.group(3)}{m.group(4)}",
        source,
    )
    source = re.sub(
        r"(\bmap_location\s*=\s*)(['\"])cuda((?::\d+)|(?:\d*))(['\"])",
        lambda m: f"{m.group(1)}{m.group(2)}gcu{m.group(3)}{m.group(4)}",
        source,
    )
    if "import tensorplay_gcu" not in source:
        lines = source.splitlines(keepends=True)
        insert = 0
        for i, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith(("from __future__", "#!", "# -*-")):
                insert = i + 1
            elif stripped and not stripped.startswith(("#", "import ", "from ")):
                break
        lines.insert(insert, "import tensorplay_gcu\n")
        source = "".join(lines)
    # Validate the rewrite before handing it back.
    ast.parse(source)
    return source


def transfer_to_gcu_file(path: str, output: str | None = None) -> str:
    """Rewrite a file in place (or to ``output``) and return the new text."""
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    result = transfer_to_gcu(source)
    with open(output or path, "w", encoding="utf-8") as handle:
        handle.write(result)
    return result


def transfer_to_gcu_module(module) -> None:
    """Patch a loaded module's tensor helpers to place values on ``gcu``."""
    import tensorplay as tp

    if hasattr(module, "Tensor"):
        tp.utils.generate_methods_for_privateuse1_backend()
    return None
