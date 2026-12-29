"""Pure-Python core (standard library only; no Binary Ninja, no file I/O).

:func:`~.inventory.analyze` turns call sites into an :class:`~.model.Inventory`;
:mod:`.naming` plans function names and prototypes; :mod:`.report` renders it.
"""

from __future__ import annotations

__all__ = ["analyze"]

from .inventory import analyze
