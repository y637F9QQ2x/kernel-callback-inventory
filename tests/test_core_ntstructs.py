"""GUID, UNICODE_STRING, OBJECT_ATTRIBUTES and C-string decoding."""

from __future__ import annotations

import pytest

from builders import Image, guid_bytes
from kernel_callback_inventory.core.errors import ParseError
from kernel_callback_inventory.core.memory import Memory
from kernel_callback_inventory.core.ntstructs import (MAX_STRING_BYTES, clean_import_name, format_guid,
                                                      read_ascii_z, read_guid, read_object_attributes_name,
                                                      read_unicode_string, read_utf16_z, symbol_label)

GUID = "{6FE69556-704A-47A0-8F24-C28D936FDA47}"


def test_guid_round_trip_and_literal_bytes():
    # Data1 0x6FE69556 little-endian first, then Data2, Data3, then the 8 Data4 bytes in order.
    raw = bytes.fromhex("5695e66f4a70a0478f24c28d936fda47")
    assert format_guid(raw) == GUID and guid_bytes(GUID) == raw
    assert format_guid(bytes.fromhex("6fe69556704a47a08f24c28d936fda47"), little=False) == GUID
    with pytest.raises(ParseError):
        format_guid(b"short")
    image = Image()
    image.put(image.rdata, raw)
    assert read_guid(image.memory(), image.rdata) == GUID


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_unicode_string_both_layouts(pointer_size):
    image = Image(pointer_size)
    image.unicode_string(image.rdata, "370030", image.rdata + 0x40)
    assert read_unicode_string(image.memory(), image.rdata) == "370030"


def test_unicode_string_literal_x64_bytes():
    image = Image()
    image.put(image.rdata, bytes.fromhex("0400 0600 00000000") + (image.rdata + 0x20).to_bytes(8, "little"))
    image.put(image.rdata + 0x20, "AB".encode("utf-16-le"))
    assert read_unicode_string(image.memory(), image.rdata) == "AB"


def test_unicode_string_edge_cases():
    image = Image()
    memory = image.memory()
    assert read_unicode_string(memory, image.rdata) == ""  # Length 0
    image.u16(image.rdata, 4)
    image.u16(image.rdata + 2, 4)
    with pytest.raises(ParseError, match="NULL"):
        read_unicode_string(image.memory(), image.rdata)
    image.u16(image.rdata, MAX_STRING_BYTES + 2)
    image.u16(image.rdata + 2, MAX_STRING_BYTES + 2)
    with pytest.raises(ParseError, match="exceeds"):
        read_unicode_string(image.memory(), image.rdata)
    image.u16(image.rdata, 8)
    image.u16(image.rdata + 2, 4)
    with pytest.raises(ParseError, match="MaximumLength"):
        read_unicode_string(image.memory(), image.rdata)
    image.unicode_string(image.rdata, "AB", image.rdata + 0x40)
    image.u16(image.rdata, 5)  # odd length drops the dangling byte
    image.u16(image.rdata + 2, 6)
    assert read_unicode_string(image.memory(), image.rdata) == "AB"


def test_utf16_z_and_ascii_z():
    image = Image()
    image.utf16z(image.rdata, "\\Callback\\PowerState")
    assert read_utf16_z(image.memory(), image.rdata) == "\\Callback\\PowerState"
    image.put(image.rdata + 0x100, b"MyDrv\x01\x00")
    assert read_ascii_z(image.memory(), image.rdata + 0x100) == "MyDrv\\x01"


def test_strings_near_the_end_of_the_image():
    image = Image(size=0x4000)
    end = image.base + 0x4000
    image.utf16z(end - 6, "AB")
    assert read_utf16_z(image.memory(), end - 6) == "AB"
    image.put(end - 3, b"ok\x00")
    assert read_ascii_z(image.memory(), end - 3) == "ok"
    with pytest.raises(ParseError):
        read_ascii_z(image.memory(), image.base + 0x5000)


def test_unterminated_strings_raise():
    image = Image()
    image.put(image.rdata, b"A" * 0x800)
    with pytest.raises(ParseError, match="no terminating NUL"):
        read_ascii_z(image.memory(), image.rdata, limit=64)
    with pytest.raises(ParseError, match="no terminating NUL"):
        read_utf16_z(image.memory(), image.rdata)
    short = Image(size=0x3008)
    short.put(short.rdata, b"A" * 8)
    with pytest.raises(ParseError):
        read_utf16_z(short.memory(), short.rdata)
    with pytest.raises(ParseError):
        read_ascii_z(short.memory(), short.rdata)


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_object_attributes_name(pointer_size):
    image = Image(pointer_size)
    attributes = image.rdata
    size = 48 if pointer_size == 8 else 24
    image.u32(attributes, size)
    image.ptr(attributes + (16 if pointer_size == 8 else 8), image.rdata + 0x80)
    image.unicode_string(image.rdata + 0x80, "\\Callback\\SetSystemTime", image.rdata + 0x100)
    assert read_object_attributes_name(image.memory(), attributes) == "\\Callback\\SetSystemTime"
    image.u32(attributes, 7)
    with pytest.raises(ParseError, match="Length"):
        read_object_attributes_name(image.memory(), attributes)
    image.u32(attributes, size)
    image.ptr(attributes + (16 if pointer_size == 8 else 8), 0)
    with pytest.raises(ParseError, match="NULL"):
        read_object_attributes_name(image.memory(), attributes)


@pytest.mark.parametrize("raw, clean", [
    ("__imp_PsProcessType", "PsProcessType"),
    ("__imp__ObRegisterCallbacks@8", "ObRegisterCallbacks"),
    ("_FltRegisterFilter@12", "FltRegisterFilter"),
    ("FltRegisterFilter@IAT", "FltRegisterFilter"),
    ("_Local", "_Local"),
    (" ExRegisterCallback ", "ExRegisterCallback"),
])
def test_clean_import_name(raw, clean):
    assert clean_import_name(raw) == clean


def test_symbol_label():
    names = {0x10: "__imp_PsThreadType", 0x20: "  "}
    assert symbol_label(names.get, 0x10) == "PsThreadType"
    assert symbol_label(names.get, 0x20) is None and symbol_label(names.get, 0x30) is None
    assert symbol_label(None, 0x10) is None and symbol_label(names.get, None) is None

    def broken(address):
        raise RuntimeError("x")

    assert symbol_label(broken, 0x10) is None
    assert isinstance(Memory(lambda a, n: bytes(n)), Memory)
