"""Records: validation and helpers."""

from __future__ import annotations

import pytest

from kernel_callback_inventory.core.model import (UNKNOWN, ArgValue, CallbackRef, CallSite, Field, Inventory,
                                                  Registration)


def test_arg_value_validation_and_description():
    assert ArgValue("const", 0x10).const == 0x10 and ArgValue("load", 0x10).const is None
    assert ArgValue("const", 0x10).describe() == "0x10"
    assert ArgValue("load", 0x10).describe() == "[0x10]"
    assert ArgValue("stack").describe() == "stack" and UNKNOWN.describe() == "unresolved"
    with pytest.raises(ValueError):
        ArgValue("register", 1)
    with pytest.raises(TypeError):
        ArgValue("const", True)


def test_call_site_validation_and_args():
    site = CallSite("ObRegisterCallbacks", 0x1000, args=(ArgValue("const", 5),))
    assert site.arg(0).value == 5 and site.arg(1) is UNKNOWN and site.arg(None) is UNKNOWN and site.arg(-1) is UNKNOWN
    with pytest.raises(TypeError):
        CallSite("", 0)
    with pytest.raises(TypeError):
        CallSite("X", -1)
    with pytest.raises(TypeError):
        CallSite("X", 1, args=(5,))  # type: ignore[arg-type]


def test_field_runtime_flag():
    assert not Field(1).runtime and Field(1, "runtime").runtime and Field(None, "runtime-load", 4).runtime


def test_inventory_helpers():
    inventory = Inventory()
    assert inventory.empty and inventory.callbacks() == [] and inventory.unpaired() == []
    reg = Registration(CallSite("X", 1), "k", "g", callbacks=[CallbackRef("ex_callback", 0x10)], status="unpaired")
    inventory.registrations.append(reg)
    assert not inventory.empty and inventory.callbacks() == [(reg, reg.callbacks[0])]
    assert inventory.unpaired() == [reg]
