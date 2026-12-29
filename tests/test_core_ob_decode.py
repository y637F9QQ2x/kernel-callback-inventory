"""OB_CALLBACK_REGISTRATION decoding for 64-bit and 32-bit layouts."""

from __future__ import annotations

import pytest

from builders import Image, c, ld, ob_registration
from kernel_callback_inventory.core.errors import ParseError
from kernel_callback_inventory.core.ob_decode import MAX_OB_OPERATIONS, decode_ob_registration, operation_names


def test_literal_x64_layout():
    """Bytes laid out by hand from wdm.h, independent of the test builder."""
    image = Image()
    reg = image.rdata
    ops = image.rdata + 0x200
    image.put(reg, bytes.fromhex("0001 0100 00000000"))  # Version 0x0100, count 1, padding
    image.put(reg + 8, bytes.fromhex("0c00 0e00 00000000") + (reg + 0x100).to_bytes(8, "little"))  # Altitude
    image.put(reg + 0x100, "321000".encode("utf-16-le"))
    image.put(reg + 24, (0xAABB).to_bytes(8, "little"))  # RegistrationContext
    image.put(reg + 32, ops.to_bytes(8, "little"))  # OperationRegistration
    image.put(ops, (0x140003F00).to_bytes(8, "little") + bytes.fromhex("01000000 00000000"))
    image.put(ops + 16, (0x140001600).to_bytes(8, "little") + (0x140001700).to_bytes(8, "little"))
    decoded = decode_ob_registration(image.memory(), reg, {0x140003F00: "__imp_PsProcessType"}.get)
    assert decoded.version == 0x0100 and decoded.operation_count == 1 and decoded.altitude == "321000"
    assert decoded.context.value == 0xAABB and decoded.notes == []
    (op,) = decoded.operations
    assert op.object_type == "PsProcessType" and op.operation_mask == 1
    assert op.pre.value == 0x140001600 and op.post.value == 0x140001700


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_builder_layouts_round_trip(pointer_size):
    image = Image(pointer_size)
    t = image.text
    ob_registration(image, image.rdata, altitude="385201",
                    operations=[(image.rdata + 0x700, 3, t + 0x10, 0), (image.rdata + 0x708, 2, 0, t + 0x20)])
    names = {image.rdata + 0x700: "PsProcessType", image.rdata + 0x708: "PsThreadType"}
    decoded = decode_ob_registration(image.memory(), image.rdata, names.get)
    assert decoded.altitude == "385201" and len(decoded.operations) == 2
    first, second = decoded.operations
    assert (first.object_type, first.operation_mask, first.pre.value, first.post.value) == \
        ("PsProcessType", 3, t + 0x10, 0)
    assert (second.object_type, second.operation_mask, second.pre.value, second.post.value) == \
        ("PsThreadType", 2, 0, t + 0x20)


def test_runtime_stores_fill_fields():
    image = Image()
    t = image.text
    reg = image.data_section
    ob_registration(image, reg, operations=[(0, 1, 0, 0)])
    ops = reg + 0x100
    image.stores += [(ops, 8, ld(0x140003F08)), (ops + 16, 8, c(t + 0x40))]
    decoded = decode_ob_registration(image.memory(), reg, {0x140003F08: "__imp_ExDesktopObjectType"}.get)
    (op,) = decoded.operations
    assert op.object_type == "ExDesktopObjectType" and op.object_type_field.source == "runtime-load"
    assert op.pre.value == t + 0x40 and op.pre.source == "runtime"


def test_notes_for_unusual_registrations():
    image = Image()
    ob_registration(image, image.rdata, version=0x0200, count=0, ops_address=0)
    decoded = decode_ob_registration(image.memory(), image.rdata)
    assert any("not OB_FLT_REGISTRATION_VERSION" in n for n in decoded.notes)
    assert any("OperationRegistrationCount is 0" in n for n in decoded.notes)
    ob_registration(image, image.rdata + 0x400, count=2, ops_address=0, version=0x0100)
    decoded = decode_ob_registration(image.memory(), image.rdata + 0x400)
    assert any("filled at run time" in n for n in decoded.notes) and decoded.operations == []


def test_unreadable_altitude_and_operations_are_notes():
    image = Image()
    reg = image.rdata
    ob_registration(image, reg, operations=[(0, 1, 0, 0)])
    image.u16(reg + 8, 2)
    image.ptr(reg + 16, 0)  # Altitude buffer NULL
    image.ptr(reg + 32, image.base + 0x7FF0)  # operation array runs off the image
    image.u16(reg + 2, 3)
    decoded = decode_ob_registration(image.memory(), reg)
    assert decoded.altitude is None and any("Altitude not readable" in n for n in decoded.notes)
    assert any("at least" in n for n in decoded.notes)


def test_count_cap_is_reported_not_silent():
    image = Image()
    reg = image.rdata
    # Every declared entry is written: an all-zero entry is reported as filled at run time, not decoded.
    ob_registration(image, reg, operations=[(0, 1, 0, 0)] * (MAX_OB_OPERATIONS + 10))
    image.u16(reg + 2, MAX_OB_OPERATIONS + 10)
    decoded = decode_ob_registration(image.memory(), reg)
    assert len(decoded.operations) == MAX_OB_OPERATIONS
    assert any(f"at least {MAX_OB_OPERATIONS + 10}" in n for n in decoded.notes)


def test_unreadable_header_raises():
    image = Image()
    with pytest.raises(ParseError):
        decode_ob_registration(image.memory(), image.base + 0x7FF8)


def test_operation_names():
    assert operation_names(3) == ["OB_OPERATION_HANDLE_CREATE", "OB_OPERATION_HANDLE_DUPLICATE"]
    assert operation_names(0x10) == ["0x10"] and operation_names(0) == []
