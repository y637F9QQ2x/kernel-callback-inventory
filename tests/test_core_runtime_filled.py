"""Structures and strings filled at run time in ways the store overlay does not see are never decoded as zeros.

Two such ways exist.  ``RtlInitUnicodeString(&g.Altitude, L"...")`` fills a
UNICODE_STRING by a call, not a store: the string is read from the call's source
(:meth:`Memory.set_string_inits`).  A registration header that is all zero in the
image with nothing filling it (a copy, a helper, a pointer in a variable) is unknown:
:meth:`Memory.require_filled` is the single check every header decoder uses, and the
analysis reports it as a loss (a warning, a partial inventory, "unresolved" details).
"""

from __future__ import annotations

import random

import pytest

from builders import STACK, UNK, Image, c, flt_registration, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory.core.byte_reader import ByteReader
from kernel_callback_inventory.core.errors import ParseError
from kernel_callback_inventory.core.flt_decode import decode_flt_registration
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.memory import MAX_STRING_INITS, Memory
from kernel_callback_inventory.core.model import ArgValue
from kernel_callback_inventory.core.ntstructs import read_object_attributes_name, read_unicode_string
from kernel_callback_inventory.core.ob_decode import decode_ob_registration
from kernel_callback_inventory.core.report import json_text, markdown_report
from kernel_callback_inventory.core.wfp_decode import decode_wfp_callout


def _cm(image: Image, altitude: int):
    return site("CmRegisterCallbackEx", image.text + 0x100, c(image.text + 0x10), c(altitude), UNK, UNK,
                c(image.data_section + 0x700), UNK)


# the central checks


def test_require_filled_property():
    """Property: a structure is rejected iff all zero, no store overlaps it and no string init lies inside it."""
    rng = random.Random(4321)
    for _ in range(600):
        base = 0x140005000
        size = rng.choice((8, 16, 20, 40, 48))
        raw = bytes(size) if rng.random() < 0.6 else bytes(rng.choice((0, 0, rng.randrange(1, 256)))
                                                           for _ in range(size))
        overlay = {} if rng.random() < 0.6 else {base: [(2, ArgValue("const", 1))]}
        memory = Memory(lambda address, length: bytes(length))
        inside = rng.random() < 0.3
        outside = rng.random() < 0.3
        inits = []
        if inside:
            inits.append((base + rng.randrange(size), ArgValue("const", 0x140003000)))
        if outside:
            inits.append((rng.choice((base - 8, base + size, base + size + 0x100)), ArgValue("const", 0x140003000)))
        memory.set_string_inits(inits)
        reader = ByteReader(raw, base=base, where="S")
        expect = not any(raw) and not overlay and not inside
        assert memory.initialized_within(base, size) == inside
        if expect:
            with pytest.raises(ParseError, match="all zero in the image") as info:
                memory.require_filled(reader, overlay, "the S")
            assert info.value.where == "S"
        else:
            memory.require_filled(reader, overlay, "the S")


def test_string_init_table_ignores_junk_and_is_replaced():
    memory = Memory(lambda address, length: bytes(length))
    memory.set_string_inits([(0x1000, c(1)), (0x1000, UNK), "bad", (0, c(1)), (True, c(1)), (0x2000, "x"), (1, 2, 3)])
    assert memory.string_inits(0x1000) == [c(1), UNK] and memory.string_inits(0x2000) == []
    assert memory.initialized_within(0x1000, 1) and not memory.initialized_within(0x1001, 0x100)
    memory.set_string_inits([])
    assert memory.string_inits(0x1000) == [] and not memory.initialized_within(0, 1 << 40)


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_rtl_init_unicode_string_outcomes(pointer_size):
    """Fault injection over every kind of RtlInitUnicodeString source: one text, or a ParseError, never ""."""
    image = Image(pointer_size)
    us, text, other = image.data_section, image.rdata, image.rdata + 0x100
    image.utf16z(text, "385100")
    image.utf16z(other, "385200")
    cases = [
        ([c(text)], "385100"),
        ([c(text), c(text)], "385100"),
        ([c(0)], ""),
        ([c(text), c(other)], "2 different strings ('385100', '385200')"),
        ([UNK], "source that is not resolved (unresolved)"),
        ([ld(image.data_section + 0x400)], "source that is not resolved ([0x"),
        ([STACK], "source that is not resolved (stack)"),
        ([c(image.base + 0x7FFF)], "RtlInitUnicodeString source"),
        ([c(text)] * (MAX_STRING_INITS + 1), f"at least {MAX_STRING_INITS + 1} RtlInitUnicodeString calls"),
    ]
    for sources, expected in cases:
        memory = image.memory()
        memory.set_string_inits((us, source) for source in sources)
        runtime: list = []
        if expected in ("385100", ""):
            assert read_unicode_string(memory, us, runtime=runtime, required=True) == expected
            assert runtime == ["RtlInitUnicodeString"]
        else:
            with pytest.raises(ParseError) as info:
                read_unicode_string(memory, us, runtime=runtime, required=True)
            assert expected in str(info.value) and runtime == []
    memory = image.memory()
    memory.set_string_inits([(us, c(text))])
    assert read_unicode_string(memory, us) == "385100"  # no runtime list: the value is still used
    image.stores.append((us, 2, c(12)))  # a direct store as well: which one wins is not known
    memory = image.memory()
    memory.set_string_inits([(us, c(text))])
    with pytest.raises(ParseError, match="both by RtlInitUnicodeString and by direct stores"):
        read_unicode_string(memory, us)


def test_required_unicode_string_that_is_all_zero_is_unknown():
    image = Image()
    us = image.data_section
    assert read_unicode_string(image.memory(), us) == ""  # not required: the image value, as before
    with pytest.raises(ParseError, match="all zero in the image"):
        read_unicode_string(image.memory(), us, required=True)
    image.u16(us + 2, 2)  # MaximumLength 2, Length 0: statically an empty string, which is a fact
    assert read_unicode_string(image.memory(), us, required=True) == ""


def test_object_attributes_name_from_rtl_init_unicode_string():
    """ExCreateCallback's name UNICODE_STRING filled by RtlInitUnicodeString is read from the call's source."""
    image = Image()
    attributes, name = image.rdata + 0x900, image.data_section + 0x40
    image.u32(attributes, 48)
    image.ptr(attributes + 16, name)
    image.utf16z(image.rdata + 0x100, "\\Callback\\SetSystemTime")
    sites = [site("RtlInitUnicodeString", 0x20, c(name), c(image.rdata + 0x100)),
             site("ExCreateCallback", 0x23, c(image.data_section), c(attributes), c(0), c(1))]
    result = analyze(sites, image.memory())
    assert result.callback_objects[0]["name"] == "\\Callback\\SetSystemTime"
    assert not result.callback_objects[0]["guessed"] and not result.partial
    runtime: list = []
    memory = image.memory()
    memory.set_string_inits([(name, c(image.rdata + 0x100))])
    assert read_object_attributes_name(memory, attributes, runtime=runtime) == "\\Callback\\SetSystemTime"
    assert runtime == ["RtlInitUnicodeString"]


# the inspection repros


def test_cm_altitude_set_by_rtl_init_unicode_string_issue_repro():
    image = Image()
    alt, text = image.data_section + 0x40, image.rdata + 0x200
    image.utf16z(text, "385100")
    rtl = site("RtlInitUnicodeString", 0x140001090, c(alt), c(text))
    result = analyze([rtl, _cm(image, alt)], image.memory())
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "385100" and not result.partial and not result.warnings
    assert "Altitude is set at run time (RtlInitUnicodeString); the run-time value is shown" in reg.notes
    # Without the call, the zero bytes are unknown: a loss, never an empty altitude.
    result = analyze([_cm(image, alt)], image.memory())
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "unresolved" and result.partial
    assert any("Altitude not readable" in w and "all zero in the image" in w for w in result.warnings)
    assert '"Altitude": ""' not in json_text(result)


def test_ob_altitude_set_by_rtl_init_unicode_string_issue_repro():
    image = Image()
    t, ob, ops, text = image.text, image.data_section, image.data_section + 0x100, image.rdata + 0x200
    image.utf16z(text, "321000")
    image.stores += [(ob, 2, c(0x0100)), (ob + 2, 2, c(1)), (ob + 32, 8, c(ops)), (ops, 8, ld(0x140007900)),
                     (ops + 8, 4, c(1)), (ops + 16, 8, c(t + 0x10))]
    names = {0x140007900: "__imp_PsProcessType"}.get
    sites = [site("RtlInitUnicodeString", t + 0x90, c(ob + 8), c(text)),
             site("ObRegisterCallbacks", t + 0x100, c(ob), c(ob + 0x900))]
    result = analyze(sites, image.memory(), names)
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "321000 (set at run time)" and not result.partial
    assert any(n.startswith("Altitude is set at run time (RtlInitUnicodeString)") for n in reg.notes)
    assert [cb.address for cb in reg.callbacks] == [t + 0x10]
    # Without the call the Altitude is all zero and nothing fills it: unresolved and a loss, not "".
    result = analyze(sites[1:], image.memory(), names)
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "unresolved" and result.partial
    assert any("Altitude not readable" in w and "all zero" in w for w in result.warnings)


def test_ob_header_all_zero_without_stores_issue_repro():
    image = Image(8)
    result = analyze([site("ObRegisterCallbacks", 0x140001100, c(image.data_section), c(image.data_section + 0x200))],
                     image.memory())
    (reg,) = result.registrations
    assert result.partial and reg.callbacks == []
    assert any("OB_CALLBACK_REGISTRATION not decoded" in w and "all zero in the image" in w for w in result.warnings)
    assert any("all zero in the image" in u for u in reg.unresolved)
    assert "Version" not in reg.details and "OperationRegistrationCount" not in reg.details
    assert not any("ObRegisterCallbacks rejects" in n or "0x0000" in n for n in reg.notes)
    assert "OB_CALLBACK_REGISTRATION not decoded" in markdown_report(result, "r")
    with pytest.raises(ParseError, match="the OB_CALLBACK_REGISTRATION is all zero"):
        decode_ob_registration(image.memory(), image.data_section)
    # Only an RtlInitUnicodeString into its Altitude: the header is filled by code, so it is decoded.
    memory = image.memory()
    memory.set_string_inits([(image.data_section + 8, c(0))])
    decoded = decode_ob_registration(memory, image.data_section)
    assert decoded.altitude == "" and decoded.altitude_runtime
    assert any(n.startswith("Altitude is empty (ObRegisterCallbacks requires") for n in decoded.notes)


def test_wfp_callout_all_zero_without_stores_issue_repro():
    image = Image(8)
    result = analyze([site("FwpsCalloutRegister3", 0x140001100, UNK, c(image.data_section),
                           c(image.data_section + 0x200))], image.memory())
    (reg,) = result.registrations
    assert result.partial and reg.callbacks == []
    assert any("FWPS_CALLOUT3 not decoded" in w and "all zero in the image" in w for w in result.warnings)
    assert not any("classifyFn is NULL" in n for n in reg.notes)
    with pytest.raises(ParseError, match="the FWPS_CALLOUT0 is all zero"):
        decode_wfp_callout(Image(4).memory(), Image(4).data_section, 0)


def test_wfp_static_null_classify_is_stated_as_an_image_value():
    image = Image()
    wfp_callout(image, image.rdata, notify=image.text)
    decoded = decode_wfp_callout(image.memory(), image.rdata, 1)
    assert "classifyFn is NULL in the image and no code the analysis sees stores into it " \
           "(FwpsCalloutRegister requires it)" in decoded.notes


def test_flt_header_all_zero_without_stores_is_unknown():
    image = Image()
    with pytest.raises(ParseError, match="the FLT_REGISTRATION header .* is all zero"):
        decode_flt_registration(image.memory(), image.data_section)
    result = analyze([site("FltRegisterFilter", image.text, UNK, c(image.data_section), STACK)], image.memory())
    assert result.partial and any("all zero in the image" in w for w in result.warnings)
    flt_registration(image, image.rdata)  # a real header is decoded as before
    assert decode_flt_registration(image.memory(), image.rdata).version == 0x0203


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_every_header_decoder_rejects_an_unfilled_header(pointer_size):
    """Fault injection: each registration structure, all zero in .bss, is a reported loss on both layouts."""
    image = Image(pointer_size)
    d, t = image.data_section, image.text
    sites = [site("ObRegisterCallbacks", t, c(d), c(d + 0x800)),
             site("FltRegisterFilter", t + 1, UNK, c(d + 0x100), STACK),
             site("FwpsCalloutRegister0", t + 2, UNK, c(d + 0x200), c(d + 0x810)),
             site("CmRegisterCallbackEx", t + 3, c(t + 0x10), c(d + 0x300), UNK, UNK, c(d + 0x820), UNK)]
    result = analyze(sites, image.memory())
    assert result.partial
    for reg in result.registrations:
        assert any(f"at {reg.site.address:#x}" in w and "all zero in the image" in w for w in result.warnings)
        assert not any(value == "" for value in reg.details.values())


# details and empty altitudes


def test_unreadable_detail_texts_are_unresolved_not_the_pointer():
    image = Image()
    t, bad = image.text, image.base + 0x7FF8
    result = analyze([_cm(image, bad),
                      site("PoRegisterPowerSettingCallback", t + 0x60, UNK, c(bad), c(t + 0x60), c(0),
                           c(image.data_section + 0x20))], image.memory())
    cm, po = result.registrations
    assert cm.details["Altitude"] == "unresolved" and po.details["SettingGuid"] == "unresolved"
    assert any("Altitude not readable" in n for n in cm.notes)
    assert any("SettingGuid not readable" in n for n in po.notes)
    assert result.partial


def test_empty_altitude_is_flagged():
    image = Image()
    alt = image.data_section + 0x40
    rtl = site("RtlInitUnicodeString", 0x140001090, c(alt), c(0))
    (reg,) = analyze([rtl, _cm(image, alt)], image.memory()).registrations
    assert reg.details["Altitude"] == ""
    assert "Altitude is empty (CmRegisterCallbackEx requires a non-empty altitude and rejects this registration)" \
        in reg.notes
    image = Image()
    ob_registration(image, image.rdata, altitude="", operations=[(0, 1, image.text + 0x10, 0)])
    decoded = decode_ob_registration(image.memory(), image.rdata)
    assert decoded.altitude == "" and any(n.startswith("Altitude is empty (ObRegisterCallbacks") for n in decoded.notes)


def test_many_rtl_init_sites_stay_bounded():
    """Thousands of calls into one string: the cap makes the value unresolved (a loss), never a slow loop."""
    image = Image()
    alt, text = image.data_section + 0x40, image.rdata + 0x200
    image.utf16z(text, "385100")
    sites = [site("RtlInitUnicodeString", 0x140001000 + i, c(alt), c(text)) for i in range(5000)]
    memory = image.memory()
    result = analyze(sites + [_cm(image, alt)], memory)
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "unresolved" and result.partial
    assert any("at least 5000 RtlInitUnicodeString calls" in w for w in result.warnings)
    assert memory.bytes_read < 4096  # no source string was read: the cap is checked first
