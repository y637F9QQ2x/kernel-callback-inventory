"""Structure entries that are all zero in the image and never stored to are unknown, never decoded zeros.

A ``.bss`` array filled at run time by code the analysis does not see (a copy or a
loop) reads as zeros; decoding those zeros would report, for example, up to 256
IRP_MJ_CREATE operations with NULL callbacks as facts.  :meth:`Memory.unfilled` is
the single check every array decoder uses.
"""

from __future__ import annotations

import random

from builders import STACK, UNK, Image, c, flt_registration, ob_registration, site
from kernel_callback_inventory.core.byte_reader import ByteReader
from kernel_callback_inventory.core.flt_decode import decode_flt_registration
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.memory import Memory
from kernel_callback_inventory.core.model import ArgValue
from kernel_callback_inventory.core.ob_decode import decode_ob_registration
from kernel_callback_inventory.core.report import json_text, markdown_report


def test_unfilled_property():
    """Property: an entry is unfilled iff every byte is zero and no run-time store targets it."""
    rng = random.Random(1234)
    for _ in range(500):
        size = rng.choice((16, 20, 28, 32, 56))
        raw = bytes(size) if rng.random() < 0.5 else bytes(rng.choice((0, 0, 0, rng.randrange(256)))
                                                            for _ in range(size))
        overlay = {} if rng.random() < 0.5 else {0x1000: [(1, ArgValue("const", 0))]}
        reader = ByteReader(raw, base=0x1000)
        assert Memory.unfilled(reader, overlay) == (not any(raw) and not overlay)
        assert Memory.unfilled(reader, None) == (not any(raw))


def test_flt_operations_zero_filled_without_stores_are_unknown():
    """The inspection repro: a .bss operation array filled by a copy is not 256 IRP_MJ_CREATE entries."""
    image = Image()
    t, reg, ops = image.text, image.rdata, image.data_section
    flt_registration(image, reg, ops_address=ops, terminate=False)
    decoded = decode_flt_registration(image.memory(), reg)
    assert decoded.operations == []
    assert len(decoded.losses) == 1 and "operation entry 0 is all zero" in decoded.losses[0]
    assert "at least 0 operations" in decoded.losses[0]
    result = analyze([site("FltRegisterFilter", t, UNK, c(reg), STACK)], image.memory())
    (registration,) = result.registrations
    assert result.partial and registration.details["Operations"] == []
    assert any("operation entry 0 is all zero" in w for w in result.warnings)
    assert "IRP_MJ_CREATE" not in markdown_report(result, "r") and "IRP_MJ_CREATE" not in json_text(result)


def test_flt_operations_stop_at_the_first_unfilled_entry():
    image = Image()
    t, reg = image.text, image.rdata
    flt_registration(image, reg, operations=[(3, 0, t + 0x10, 0)], terminate=False)
    decoded = decode_flt_registration(image.memory(), reg)
    assert [op.major_name for op in decoded.operations] == ["IRP_MJ_READ"]
    assert any("operation entry 1 is all zero" in n and "at least 1 operations" in n for n in decoded.losses)


def test_flt_contexts_zero_filled_without_stores_are_unknown():
    image = Image()
    reg, ctx = image.rdata, image.data_section
    flt_registration(image, reg, ctx_address=ctx)
    image.put(ctx, bytes(56))  # no FLT_CONTEXT_END: the whole array is zero in the image
    decoded = decode_flt_registration(image.memory(), reg)
    assert decoded.contexts == []
    assert any("context entry 0 is all zero" in n for n in decoded.losses)


def test_flt_zero_entry_with_stores_is_decoded():
    """A store into the zero entry is code filling it: the entry is decoded from the stores."""
    image = Image()
    t, reg, ops = image.text, image.rdata, image.data_section
    flt_registration(image, reg, ops_address=ops, terminate=False)
    image.stores += [(ops + 8, 8, c(t + 0x40)), (ops + 32, 1, c(0x80))]
    decoded = decode_flt_registration(image.memory(), reg)
    assert [(op.major_name, op.pre.value) for op in decoded.operations] == [("IRP_MJ_CREATE", t + 0x40)]
    assert decoded.losses == []


def test_ob_zero_filled_operations_are_unknown_and_summarised():
    image = Image()
    t, reg = image.text, image.rdata
    ob_registration(image, reg, operations=[(0, 1, t + 0x10, 0)], count=12)
    decoded = decode_ob_registration(image.memory(), reg)
    assert [op.index for op in decoded.operations] == [0]
    (loss,) = decoded.losses
    assert loss.startswith("11 OperationRegistration entries are all zero") and "1, 2, 3, 4, 5, 6, 7, 8, ..." in loss
    assert "at least 11 entries" in loss
    result = analyze([site("ObRegisterCallbacks", t, c(reg), c(image.data_section))], image.memory())
    assert result.partial and any("11 OperationRegistration entries" in w for w in result.warnings)
    image = Image()
    ob_registration(image, image.rdata, operations=[(0, 1, t + 0x10, 0)], count=2)
    (loss,) = decode_ob_registration(image.memory(), image.rdata).losses
    assert loss.startswith("1 OperationRegistration entry is all zero") and "(index 1)" in loss


def test_unreadable_strings_make_a_single_callback_object_guess_uncertain():
    image = Image()
    d = image.data_section
    image.utf16z(image.rdata + 0x300, "\\Callback\\SetSystemTime")
    sites = [
        site("RtlInitUnicodeString", 0x20, STACK, c(image.rdata + 0x300)),
        site("RtlInitUnicodeString", 0x21, STACK, c(image.base + 0x7FFF)),  # one byte before the end: unreadable
        site("ExCreateCallback", 0x23, c(d), STACK, c(0), c(1)),
    ]
    result = analyze(sites, image.memory())
    assert result.callback_objects[0]["name"] == "\\Callback\\SetSystemTime" and result.callback_objects[0]["guessed"]
    assert any("could not be read while guessing" in w and "may be wrong" in w for w in result.warnings)
    result = analyze(sites[1:], image.memory())
    assert result.callback_objects[0]["name"] is None
    assert any("could not be read while guessing" in w and "no name was guessed" in w for w in result.warnings)
