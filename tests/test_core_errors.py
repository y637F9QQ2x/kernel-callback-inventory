"""ParseError and LimitError carry the location of the problem."""

from __future__ import annotations

from kernel_callback_inventory.core.errors import LimitError, ParseError


def test_parse_error_message_and_location():
    plain = ParseError("bad")
    assert str(plain) == "bad" and plain.where is None and plain.message == "bad"
    located = ParseError("bad", "FLT_REGISTRATION@0x10")
    assert str(located) == "bad (at FLT_REGISTRATION@0x10)" and located.where == "FLT_REGISTRATION@0x10"


def test_limit_error_is_a_parse_error():
    error = LimitError("too big", "x")
    assert isinstance(error, ParseError) and "too big" in str(error)
