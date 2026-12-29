"""Memory: bounded reads, the read budget and runtime-store overlays."""

from __future__ import annotations

import pytest

from builders import Image, c, ld
from kernel_callback_inventory.core.errors import LimitError, ParseError
from kernel_callback_inventory.core.memory import MAX_READ, Memory, StoreLoss, runtime_note
from kernel_callback_inventory.core.model import ArgValue, Field


def test_reads_and_errors():
    image = Image()
    image.u32(image.rdata, 0x11223344)
    memory = image.memory()
    assert memory.read(image.rdata, 4) == bytes.fromhex("44332211")
    assert memory.reader(image.rdata, 4).u32(0) == 0x11223344
    with pytest.raises(ParseError, match="only 0 of 4"):
        memory.read(image.base + 0x10000, 4)
    with pytest.raises(ParseError, match="invalid address"):
        memory.read(0, 4)
    with pytest.raises(ParseError, match="invalid address"):
        memory.read(1 << 64, 4)
    with pytest.raises(LimitError):
        memory.read(image.rdata, MAX_READ + 1)


def test_reader_exceptions_become_parse_errors():
    def broken(address, length):
        raise OSError("boom")

    with pytest.raises(ParseError, match="boom"):
        Memory(broken).read(0x1000, 4)
    with pytest.raises(ParseError):
        Memory(lambda a, n: "text").read(0x1000, 4)


def test_budget_is_enforced():
    memory = Memory(lambda a, n: bytes(n), budget=10)
    memory.read(0x1000, 8)
    with pytest.raises(LimitError, match="budget"):
        memory.read(0x1000, 8)
    assert memory.bytes_read == 8


def test_constructor_validation():
    with pytest.raises(TypeError):
        Memory(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Memory(lambda a, n: b"", pointer_size=2)


def test_overlay_field_resolution():
    image = Image()
    base = image.data_section
    image.ptr(base, 0x1234)
    image.stores += [(base + 8, 8, c(0x5555)), (base + 16, 8, ld(0x9999)), (base + 24, 8, ArgValue("stack", 0)),
                     (base + 32, 8, c(1)), (base + 32, 8, c(2)), (base + 40, 4, c(7)), (base + 0x1000, 8, c(1))]
    memory = image.memory()
    reader = memory.reader(base, 48)
    overlay = memory.overlay(base, 48)
    assert memory.overlay(base, 48) is overlay  # cached
    assert memory.field(reader, 0, 8, overlay).source == "static"
    assert memory.field(reader, 8, 8, overlay).value == 0x5555
    loaded = memory.field(reader, 16, 8, overlay)
    assert loaded.value is None and loaded.source == "runtime-load" and loaded.load_from == 0x9999
    assert memory.field(reader, 24, 8, overlay).source == "runtime-unknown"
    assert memory.field(reader, 32, 8, overlay).source == "runtime-ambiguous"
    # A narrower store is never ignored: a constant one is assembled over the static bytes.
    narrow = memory.field(reader, 40, 8, overlay)
    assert narrow.source == "runtime-composed" and narrow.value == 7 and narrow.widths == (4,) and narrow.static == 0
    assert memory.field(reader, 0, 8).source == "static"


def test_overlay_tolerates_bad_store_callbacks():
    def raising(address, length):
        raise RuntimeError("no")

    assert Memory(lambda a, n: bytes(n), stores=raising).overlay(0x1000, 8) == {}
    junk = [None, (1, 2), ("a", 8, ArgValue()), (0x1000, 8, 5), (0x1000, 8, ArgValue("const", 3))]
    memory = Memory(lambda a, n: bytes(n), stores=lambda a, n: junk)
    assert memory.overlay(0x1000, 8) == {0x1000: [(8, ArgValue("const", 3))]}


def test_overlay_losses_are_recorded(monkeypatch):
    from kernel_callback_inventory.core import memory as memory_module

    def raising(address, length):
        raise RuntimeError("broken")

    memory = Memory(lambda a, n: bytes(n), stores=raising)
    assert memory.overlay(0x1000, 8) == {} and "could not be read (broken)" in memory.losses[0]
    monkeypatch.setattr(memory_module, "MAX_STORES", 2)
    endless = Memory(lambda a, n: bytes(n), stores=lambda a, n: iter(lambda: (a, 8, ArgValue("const", 1)), None))
    assert endless.overlay(0x2000, 8) == {0x2000: [(8, ArgValue("const", 1))] * 2}
    assert "at least 3 run-time stores" in endless.losses[0]
    clean = Memory(lambda a, n: bytes(n), stores=lambda a, n: [(a, 8, ArgValue("const", 1))])
    clean.overlay(0x3000, 8)
    assert clean.losses == []


def test_a_store_that_starts_before_a_structure_and_overlaps_it_is_kept():
    from kernel_callback_inventory.core.memory import MAX_STORE_WIDTH

    image = Image()
    at = image.rdata + 0x100
    image.put(at, bytes(range(1, 17)))
    image.stores.append((at - 8, 16, c(0x1122334455667788_99AABBCCDDEEFF00 & ((1 << 128) - 1))))
    image.stores.append((at - 8, 8, c(5)))  # ends where the structure starts: not part of it
    image.stores.append((at - MAX_STORE_WIDTH, 4, c(6)))  # outside the lead window
    memory = image.memory()
    overlay = memory.overlay(at, 16)
    assert list(overlay) == [at - 8] and overlay[at - 8][0][0] == 16
    field = memory.field(memory.reader(at, 16), 0, 8, overlay)
    assert field.source == "runtime-composed" and field.value == 0x1122334455667788
    assert memory.field(memory.reader(at, 16), 8, 8, overlay).source == "static"
    assert memory.losses == []
    # The lead window is asked for separately, and only for stores that start before the structure.
    asked = []
    probe = Memory(image.read, stores=lambda a, n: asked.append((a, n)) or [])
    probe.overlay(at, 16)
    assert asked == [(at, 16), (at - (MAX_STORE_WIDTH - 1), MAX_STORE_WIDTH - 1)]
    low = Memory(lambda a, n: bytes(n), stores=lambda a, n: asked.append((a, n)) or [])
    asked.clear()
    low.overlay(1, 8)
    assert asked == [(1, 8)]  # nothing below address 1


def test_a_wide_store_reaching_in_from_before_is_a_loss():
    image = Image()
    at = image.rdata + 0x100
    image.stores.append((at - 4, 100, c(1)))
    memory = image.memory()
    assert memory.overlay(at, 16) == {} and "100-byte run-time store" in memory.losses[0]


def test_store_losses_from_the_callback_are_recorded_and_never_used_as_stores():
    image = Image()
    base = image.data_section
    image.stores += [(base, 4, c(7))]
    memory = image.memory()
    real = memory._stores

    def stores(address, length):
        return [StoreLoss("a reference could not be read")] + list(real(address, length))

    memory._stores = stores
    overlay = memory.overlay(base, 8)
    assert overlay == {base: [(4, c(7))]}
    assert len(memory.losses) == 2  # the structure, and the bytes just before it (each callback call reports)
    assert all("were not all read (a reference could not be read)" in loss for loss in memory.losses)


def test_runtime_note_covers_every_field_source():
    assert runtime_note(Field(5), "X") is None
    assert runtime_note(Field(5, "runtime", static=1), "X") == \
        "X is set to 0x5 at run time (the image holds 0x1); the run-time value is shown"
    assert runtime_note(Field(5, "runtime-composed"), "X") == "X is set to 0x5 at run time; the run-time value is shown"
    assert runtime_note(Field(None, "runtime-unknown", static=1), "X") == "X is stored at run time from an unresolved value"
    assert runtime_note(Field(None, "runtime-load", 0x40), "X") == "X is stored at run time from the global at 0x40"
    assert runtime_note(Field(None), "X") is None
    image = Image()
    image.u32(image.data_section, 9)
    image.stores += [(image.data_section, 4, c(3))]
    memory = image.memory()
    reader = memory.reader(image.data_section, 8)
    notes, runtime = [], []
    value = memory.scalar(reader, 0, 4, memory.overlay(image.data_section, 8), "Flags", notes, runtime, "F")
    assert value.value == 3 and runtime == ["F"] and notes == [
        "Flags is set to 0x3 at run time (the image holds 0x9); the run-time value is shown"]
    assert memory.scalar(reader, 4, 4, {}, "Rest", notes, runtime).value == 0 and len(notes) == 1
