"""The single bounded, cancellable iteration: caps, cancellation polling, failure capture, one item at a time."""

from __future__ import annotations

import itertools

import pytest

from kernel_callback_inventory.core.bounds import Bounded, at_least


def test_bounded_caps_polls_and_reports_failures():
    events = []
    loop = Bounded(range(10), cap=3, on_cap=lambda cap: events.append(("cap", cap)))
    assert list(loop) == [0, 1, 2] and loop.capped and loop.stopped and events == [("cap", 3)]
    assert list(Bounded(range(3), cap=3)) == [0, 1, 2]  # exactly the cap: nothing was dropped, no cap
    polls = []
    loop = Bounded(range(10), cancelled=lambda: polls.append(1) or len(polls) == 3, poll_every=2,
                   on_cancel=lambda count: events.append(("cancel", count)))
    assert list(loop) == [0, 1, 2, 3] and loop.was_cancelled and events[-1] == ("cancel", 4) and len(polls) == 3

    def broken():
        yield 1
        raise RuntimeError("listing failed")

    loop = Bounded(broken(), on_error=lambda count, exc: events.append(("error", count, str(exc))))
    assert list(loop) == [1] and loop.failed and events[-1] == ("error", 1, "listing failed")
    with pytest.raises(RuntimeError):
        list(Bounded(broken()))

    class Unlistable:
        def __iter__(self):
            raise RuntimeError("no iterator")

    loop = Bounded(Unlistable(), on_error=lambda count, exc: events.append(("error", count)))
    assert list(loop) == [] and loop.failed
    with pytest.raises(RuntimeError):
        list(Bounded(Unlistable()))
    assert list(Bounded(range(2), cap=-1)) == [] and at_least(3, "sites") == "at least 3 sites"
    with pytest.raises(ValueError):
        Bounded(range(1), poll_every=0)


def test_bounded_pulls_items_one_at_a_time():
    taken = []

    def endless():
        for index in itertools.count():
            taken.append(index)
            yield index

    assert list(Bounded(endless(), cap=4)) == [0, 1, 2, 3] and len(taken) == 5  # cap + 1: never the whole input
