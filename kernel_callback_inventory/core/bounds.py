"""The single bounded, cancellable iteration used by every loop over input whose size the caller does not control.

Every loop of the plugin over view data (symbols, code references, call sites,
plans, annotated sites, stored records) runs through :class:`Bounded`, so each one
has a named cap, polls cancellation at a fixed period, reports a cap with an
"at least N" count and turns a failing iterator into a reported problem instead of
an exception.  The caller supplies the callbacks that word and record the problem.
"""

from __future__ import annotations

from typing import Callable, Generic, Iterable, Iterator, Optional, TypeVar

__all__ = ["Bounded", "at_least"]

_T = TypeVar("_T")


def at_least(count: int, noun: str) -> str:
    """``"at least N <noun>"``: the single wording of a count that a cap or a loss made a lower bound."""
    return f"at least {count} {noun}"


class Bounded(Generic[_T]):
    """Iterate ``items`` with a cap, periodic cancellation polling and failure capture.

    * ``cap``: at most ``cap`` items are yielded.  When one more item exists, ``capped``
      is set and ``on_cap(cap)`` is called (so at least ``cap + 1`` items exist).
    * ``cancelled``: polled before the item at index ``0, poll_every, 2 * poll_every
      ...``; a true answer sets ``was_cancelled`` and calls ``on_cancel(index)`` with
      the number of items yielded so far.
    * ``on_error``: when given, an exception raised while fetching the next item stops
      the loop, sets ``failed`` and calls ``on_error(index, exc)``; without it the
      exception propagates.

    ``count`` is the number of items yielded.  The work per item is O(1) on top of the
    caller's, and the items are pulled one at a time (never listed in full).
    """

    __slots__ = ("_items", "cap", "poll_every", "_cancelled", "_on_cap", "_on_cancel", "_on_error", "count",
                 "capped", "was_cancelled", "failed")

    def __init__(self, items: Iterable[_T], *, cap: Optional[int] = None,
                 cancelled: Optional[Callable[[], bool]] = None, poll_every: int = 1,
                 on_cap: Optional[Callable[[int], None]] = None, on_cancel: Optional[Callable[[int], None]] = None,
                 on_error: Optional[Callable[[int, BaseException], None]] = None) -> None:
        if cap is not None and cap < 0:
            cap = 0
        if poll_every < 1:
            raise ValueError("poll_every must be at least 1")
        self._items = items
        self.cap = cap
        self.poll_every = poll_every
        self._cancelled = cancelled
        self._on_cap = on_cap
        self._on_cancel = on_cancel
        self._on_error = on_error
        self.count = 0
        self.capped = False
        self.was_cancelled = False
        self.failed = False

    @property
    def stopped(self) -> bool:
        """Whether the loop ended early (a cap, a cancel or a failed fetch)."""
        return self.capped or self.was_cancelled or self.failed

    def __iter__(self) -> Iterator[_T]:
        try:
            iterator = iter(self._items)
        except Exception as exc:
            if self._on_error is None:
                raise
            self.failed = True
            self._on_error(self.count, exc)
            return
        while True:
            try:
                item = next(iterator)
            except StopIteration:
                return
            except Exception as exc:
                if self._on_error is None:
                    raise
                self.failed = True
                self._on_error(self.count, exc)
                return
            if self.cap is not None and self.count >= self.cap:
                self.capped = True
                if self._on_cap is not None:
                    self._on_cap(self.cap)
                return
            if self._cancelled is not None and self.count % self.poll_every == 0 and self._cancelled():
                self.was_cancelled = True
                if self._on_cancel is not None:
                    self._on_cancel(self.count)
                return
            self.count += 1
            yield item
