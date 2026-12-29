"""Exception types raised by the core.

Every malformed, truncated or implausible input surfaces as :class:`ParseError`
(or its :class:`LimitError` subclass), never as ``IndexError``,
``struct.error``, ``RecursionError`` or ``MemoryError`` from deep inside.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

__all__ = ["LimitError", "ParseError", "attempt", "failure_reason"]


class ParseError(Exception):
    """Malformed, unreadable or implausible structure data.

    ``where`` names the offending structure or field (for example
    ``FLT_REGISTRATION@0x140003000.OperationRegistration[3]``) when it is known.
    """

    def __init__(self, message: str, where: Optional[str] = None) -> None:
        self.message = message
        self.where = where
        super().__init__(message if where is None else f"{message} (at {where})")


class LimitError(ParseError):
    """A hard cap on work or size was reached.

    Raised rather than silently dropping data, so the caller always learns that
    the input was too large to process in full.
    """


def attempt(call: Callable[[], Any]) -> Tuple[Any, Optional[Exception]]:
    """``(call(), None)``, or ``(None, exception)`` when it fails; the single per-element guard of the core.

    Every decode, text read, call site, record and registration the analysis and the
    pairing handle runs through here, so a failure on one element is reported (worded by
    :func:`failure_reason`) and that element is skipped; it never aborts the whole pass.
    """
    try:
        return call(), None
    except Exception as exc:  # one element's failure never ends the whole pass
        return None, exc


def failure_reason(exc: Exception) -> str:
    """How a failure of :func:`attempt` is worded: a ParseError's own message, else an internal error."""
    if isinstance(exc, ParseError):
        return str(exc)
    return f"internal error ({type(exc).__name__}: {exc})"
