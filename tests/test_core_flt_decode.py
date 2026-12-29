"""FLT_REGISTRATION decoding per version and pointer size."""

from __future__ import annotations

import pytest

from builders import Image, c, flt_registration
from kernel_callback_inventory.core.errors import ParseError
from kernel_callback_inventory.core.flt_decode import (FLT_CALLBACK_FIELDS, MAX_FLT_CONTEXTS, MAX_FLT_OPERATIONS,
                                                       context_type_name, decode_flt_registration,
                                                       major_function_name, registration_flag_names)


def test_literal_x64_layout():
    """An FLT_REGISTRATION (version 0x0203) laid out by hand from fltkernel.h."""
    image = Image()
    reg = image.rdata
    ops = image.rdata + 0x100
    t = image.text
    image.put(reg, bytes.fromhex("7000 0302 01000000"))  # Size 112, Version 0x0203, Flags 1
    image.put(reg + 8, (0).to_bytes(8, "little") + ops.to_bytes(8, "little"))
    image.put(reg + 24, (t + 0x100).to_bytes(8, "little"))  # FilterUnloadCallback
    image.put(reg + 104, (t + 0x900).to_bytes(8, "little"))  # SectionNotificationCallback
    image.put(ops, bytes.fromhex("00 000000 00000000") + (t + 0x300).to_bytes(8, "little") + bytes(16))
    image.put(ops + 32, bytes([0x80]))
    decoded = decode_flt_registration(image.memory(), reg)
    assert decoded.size == 112 and decoded.version == 0x0203 and decoded.notes == []
    assert decoded.flag_names == ["FLTFL_REGISTRATION_DO_NOT_SUPPORT_SERVICE_STOP"]
    assert decoded.callbacks["flt_unload"].value == t + 0x100
    assert decoded.callbacks["flt_section_notification"].value == t + 0x900
    (op,) = decoded.operations
    assert op.major_name == "IRP_MJ_CREATE" and op.pre.value == t + 0x300 and op.post.value == 0


@pytest.mark.parametrize("pointer_size", [8, 4])
@pytest.mark.parametrize("version", [0x0200, 0x0201, 0x0202, 0x0203])
def test_every_version_and_layout(pointer_size, version):
    image = Image(pointer_size)
    t = image.text
    callbacks = {role_name: t + 0x10 * (i + 1) for i, (role_name, *_rest) in enumerate(FLT_CALLBACK_FIELDS)}
    flt_registration(image, image.rdata, version=version, callbacks=callbacks,
                     operations=[(0, 0, t + 0x500, t + 0x600), (0xFF, 2, t + 0x700, 0)],
                     contexts=[(0x2, 0, t + 0x800, 0x40, b"Ctx1", t + 0x810, t + 0x820),
                               (0x8, 0, t + 0x830, (1 << (8 * pointer_size)) - 1, b"Ctx2", 0, 0)])
    decoded = decode_flt_registration(image.memory(), image.rdata)
    assert decoded.notes == []
    expected = {name for name, _f, _a, _b, since in FLT_CALLBACK_FIELDS if version >= since}
    assert set(decoded.callbacks) == expected
    for index, (role_name, *_rest) in enumerate(FLT_CALLBACK_FIELDS):
        if role_name in expected:
            assert decoded.callbacks[role_name].value == t + 0x10 * (index + 1)
    assert [op.major_name for op in decoded.operations] == ["IRP_MJ_CREATE",
                                                           "IRP_MJ_ACQUIRE_FOR_SECTION_SYNCHRONIZATION"]
    assert decoded.operations[1].flag_names == ["FLTFL_OPERATION_REGISTRATION_SKIP_CACHED_IO"]
    first, second = decoded.contexts
    assert (first.type_name, first.size, first.pool_tag, first.cleanup.value, first.allocate.value,
            first.free.value) == ("FLT_INSTANCE_CONTEXT", 0x40, "Ctx1", t + 0x800, t + 0x810, t + 0x820)
    assert second.type_name == "FLT_STREAM_CONTEXT" and second.size is None


def test_size_mismatch_and_unknown_version_are_notes():
    image = Image()
    flt_registration(image, image.rdata, version=0x0203, size=100)
    assert any("Size is 100" in n for n in decode_flt_registration(image.memory(), image.rdata).notes)
    flt_registration(image, image.rdata + 0x800, version=0x0210)
    decoded = decode_flt_registration(image.memory(), image.rdata + 0x800)
    assert any("unknown FLT_REGISTRATION version 0x0210" in n for n in decoded.notes)


def test_bad_version_raises():
    image = Image()
    image.u16(image.rdata + 2, 0x0100)
    with pytest.raises(ParseError, match="not an FLT_REGISTRATION"):
        decode_flt_registration(image.memory(), image.rdata)


def test_missing_terminator_and_unreadable_arrays_are_reported():
    image = Image()
    t = image.text
    many = [(3, 0, t + 0x10, 0)] * (MAX_FLT_OPERATIONS + 1)
    flt_registration(image, image.rdata, operations=many, terminate=False, ops_address=image.base + 0x5000)
    decoded = decode_flt_registration(image.memory(), image.rdata)
    assert len(decoded.operations) == MAX_FLT_OPERATIONS
    assert any(f"at least {MAX_FLT_OPERATIONS}" in n for n in decoded.notes)
    small = Image(size=0x3200)
    # Non-zero entries: an all-zero entry is reported as filled at run time (see test_core_runtime_scalars).
    flt_registration(small, small.rdata, operations=[(3, 0, 0, 0)] * 3, terminate=False,
                     ops_address=small.base + 0x31A0, ctx_address=small.base + 0x31F0)
    decoded = decode_flt_registration(small.memory(), small.rdata)
    assert any("operation array is not readable from entry 3" in n for n in decoded.notes)
    assert any("context array is not readable from entry 0" in n for n in decoded.notes)


def test_context_cap():
    image = Image()
    contexts = [(0x1, 0, 0, 0, b"aaaa", 0, 0)] * (MAX_FLT_CONTEXTS + 1)
    flt_registration(image, image.rdata, contexts=contexts, ctx_address=image.base + 0x5000)
    image.u16(image.base + 0x5000 + (MAX_FLT_CONTEXTS + 1) * 56, 0x1)
    decoded = decode_flt_registration(image.memory(), image.rdata)
    assert len(decoded.contexts) == MAX_FLT_CONTEXTS and any("FLT_CONTEXT_END" in n for n in decoded.notes)


def test_runtime_filled_fields():
    image = Image()
    reg = image.data_section
    flt_registration(image, reg, terminate=False, ops_address=0)
    image.stores += [(reg + 16, 8, c(0)), (reg + 24, 8, c(image.text + 0x44))]
    image.stores += [(reg + 16, 8, c(1))]
    decoded = decode_flt_registration(image.memory(), reg)
    assert decoded.callbacks["flt_unload"].value == image.text + 0x44
    assert decoded.callbacks["flt_unload"].source == "runtime"
    image2 = Image()
    flt_registration(image2, image2.data_section, terminate=False, ops_address=0)
    image2.stores.append((image2.data_section + 16, 8, c(0)))
    decoded = decode_flt_registration(image2.memory(), image2.data_section)
    assert decoded.operations == []
    image3 = Image()
    flt_registration(image3, image3.data_section, terminate=False, ops_address=0)
    from builders import ld

    image3.stores.append((image3.data_section + 16, 8, ld(0x140005800)))
    decoded = decode_flt_registration(image3.memory(), image3.data_section)
    assert any("OperationRegistration is set at run time" in n for n in decoded.notes)


def test_names():
    assert major_function_name(0x1B) == "IRP_MJ_PNP" and major_function_name(0x80) == "IRP_MJ_OPERATION_END"
    assert major_function_name(0xEC) == "IRP_MJ_VOLUME_DISMOUNT" and major_function_name(0x50) == "IRP_MJ_0x50"
    assert registration_flag_names(0x12) == ["FLTFL_REGISTRATION_SUPPORT_NPFS_MSFS", "0x10"]
    assert context_type_name(0x40) == "FLT_SECTION_CONTEXT" and context_type_name(0x3) == "0x0003"


def test_flags_stored_from_an_unresolved_value_are_unresolved_not_zero():
    from builders import UNK, ld, site
    from kernel_callback_inventory.core.inventory import analyze

    image = Image()
    reg = image.rdata
    flt_registration(image, reg, flags=1, operations=[(0, 0, image.text, 0)])
    image.stores.append((reg + 4, 4, ld(image.data_section + 0x40)))
    decoded = decode_flt_registration(image.memory(), reg)
    assert decoded.flag_names == ["unresolved"] and not decoded.flags_resolved
    assert any(n.startswith("Flags ") and "shown as unresolved" in n for n in decoded.notes)
    result = analyze([site("FltRegisterFilter", image.text, UNK, c(reg), c(image.data_section))], image.memory())
    assert result.registrations[0].details["Flags"] == ["unresolved"]
    clean = Image()
    flt_registration(clean, clean.rdata, flags=1)
    assert decode_flt_registration(clean.memory(), clean.rdata).flags_resolved
