"""Run-time stores into callback fields are never dropped (property and fault-injection tests).

Every decoded callback field goes through one helper (``_Analysis._add_field``); these
tests inject every kind of run-time store into every callback field of every decoded
structure and assert the invariant: each constant routine the code stores is listed as
a callback, and any stored value that is not a constant leaves an unresolved entry.
"""

from __future__ import annotations

import itertools
import random

import pytest

from builders import STACK, UNK, Image, c, flt_registration, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.model import FIELD_SOURCES, ArgValue, Field
from kernel_callback_inventory.core.ob_decode import decode_ob_registration


def _flt(field):
    def build(image, static):
        t, reg = image.text, image.rdata
        callbacks = {"flt_unload": static} if field == "unload" else {}
        operations = [(0, 0, static if field == "pre" else 0, static if field == "post" else 0)]
        contexts = [(1, 0, static if field == "cleanup" else 0, 0x10, b"Tag1",
                     static if field == "allocate" else 0, static if field == "free" else 0)]
        flt_registration(image, reg, callbacks=callbacks, operations=operations, contexts=contexts)
        address = {"unload": reg + 24, "pre": reg + 0x100 + 8, "post": reg + 0x100 + 16,
                   "cleanup": reg + 0x600 + 8, "allocate": reg + 0x600 + 32, "free": reg + 0x600 + 40}[field]
        return [site("FltRegisterFilter", t, UNK, c(reg), c(image.data_section))], address
    return build


def _ob(field):
    def build(image, static):
        t, reg = image.text, image.data_section
        ob_registration(image, reg, operations=[(0, 1, static if field == "pre" else 0,
                                                 static if field == "post" else 0)])
        address = reg + 0x100 + (16 if field == "pre" else 24)
        return [site("ObRegisterCallbacks", t, c(reg), c(reg + 0x900))], address
    return build


def _wfp(field):
    def build(image, static):
        t, callout = image.text, image.rdata
        wfp_callout(image, callout, **{field: static})
        address = callout + {"classify": 24, "notify": 32, "flow_delete": 40}[field]
        return [site("FwpsCalloutRegister3", t, UNK, c(callout), c(image.data_section))], address
    return build


TARGETS = {
    **{f"flt:{f}": _flt(f) for f in ("unload", "pre", "post", "cleanup", "allocate", "free")},
    **{f"ob:{f}": _ob(f) for f in ("pre", "post")},
    **{f"wfp:{f}": _wfp(f) for f in ("classify", "notify", "flow_delete")},
}


def _injections(t):
    return {
        "single": lambda a: [(a, 8, c(t + 0x30))],
        "ambiguous": lambda a: [(a, 8, c(t + 0x10)), (a, 8, c(t + 0x20))],
        "ambiguous-with-null": lambda a: [(a, 8, c(t + 0x10)), (a, 8, c(0))],
        "ambiguous-with-load": lambda a: [(a, 8, c(t + 0x10)), (a, 8, ld(0x140005F00))],
        "ambiguous-unresolved": lambda a: [(a, 8, UNK), (a, 8, STACK)],
        "load": lambda a: [(a, 8, ld(0x140005F00))],
        "unknown": lambda a: [(a, 8, UNK)],
        "composed": lambda a: [(a, 4, c((t + 0x40) & 0xFFFFFFFF)), (a + 4, 4, c((t + 0x40) >> 32))],
        "partial-unresolved": lambda a: [(a, 4, UNK), (a + 4, 4, c(0))],
        "partial-overlap": lambda a: [(a, 4, c(1)), (a, 8, c(t + 0x50))],
        "wide-zeroing": lambda a: [(a - 8, 16, UNK)],
    }


@pytest.mark.parametrize("static_null", [True, False])
@pytest.mark.parametrize("injection", sorted(_injections(0)))
@pytest.mark.parametrize("target", sorted(TARGETS))
def test_no_run_time_store_is_dropped(target, injection, static_null):
    image = Image()
    t = image.text
    static = 0 if static_null else t + 0x60
    sites, address = TARGETS[target](image, static)
    stores = _injections(t)[injection](address)
    image.stores += stores
    result = analyze(sites, image.memory())
    (reg,) = result.registrations
    listed = {cb.address for cb in reg.callbacks}
    exact = [v for where, width, v in stores if where == address and width == 8]
    if injection == "composed":
        assert t + 0x40 in listed, (target, reg.callbacks)
    else:
        expected = {v.value for v in exact if v.kind == "const" and v.value}
        if injection == "partial-overlap":
            expected = set()  # overlapping stores of unknown order: not assembled, reported unresolved
        assert expected <= listed, (target, injection, reg.callbacks)
    if injection in ("ambiguous", "ambiguous-with-null", "ambiguous-with-load") and not static_null:
        assert static in listed  # the image value stays listed beside the run-time ones
    if any(v.kind != "const" for _, _, v in stores) or injection.startswith("partial"):
        assert reg.unresolved, (target, injection)
    if injection.startswith("ambiguous"):
        assert any("different values" in n for n in reg.notes), reg.notes
    assert reg.callbacks or reg.unresolved


def test_seeded_random_store_injection_never_drops_data():
    """Random mixes of stores into random callback fields: constants listed, the rest unresolved."""
    rng = random.Random(0x4B4342)
    kinds = [lambda t: c(t + rng.randrange(1, 0x800) * 0x10), lambda t: c(0), lambda t: ld(0x140005F00),
             lambda t: UNK, lambda t: STACK]
    for _ in range(600):
        image = Image()
        t = image.text
        target = rng.choice(sorted(TARGETS))
        static = rng.choice([0, t + 0x60])
        sites, address = TARGETS[target](image, static)
        stores = [(address, 8, rng.choice(kinds)(t)) for _ in range(rng.randrange(1, 4))]
        image.stores += stores
        result = analyze(sites, image.memory())
        (reg,) = result.registrations
        listed = {cb.address for cb in reg.callbacks}
        constants = {v.value for _, _, v in stores if v.kind == "const" and v.value}
        assert constants <= listed, (target, stores, reg.callbacks)
        if any(v.kind != "const" for _, _, v in stores):
            assert reg.unresolved, (target, stores)


def test_ambiguous_flt_and_ob_fields_reported_issue_repro():
    """The inspection repro: ambiguous FLT and OB fields with NULL static bytes were silently dropped."""
    image = Image()
    t, reg = image.text, image.rdata
    flt_registration(image, reg, operations=[(0, 0, 0, 0)])
    ops = reg + 0x100
    image.stores += [(ops + 8, 8, c(t + 0x10)), (ops + 8, 8, c(t + 0x20)),
                     (reg + 24, 8, c(t + 0x30)), (reg + 24, 8, c(t + 0x40))]
    result = analyze([site("FltRegisterFilter", t, UNK, c(reg), c(image.data_section))], image.memory())
    (flt,) = result.registrations
    assert {(cb.role, cb.address) for cb in flt.callbacks} == {
        ("flt_pre", t + 0x10), ("flt_pre", t + 0x20), ("flt_unload", t + 0x30), ("flt_unload", t + 0x40)}
    assert all(cb.source == "runtime-ambiguous" for cb in flt.callbacks)
    assert sum("2 different values" in n for n in flt.notes) == 2
    image = Image()
    ob = image.data_section
    ob_registration(image, ob, operations=[(0, 1, 0, 0)])
    image.stores += [(ob + 0x110, 8, c(t + 0x10)), (ob + 0x110, 8, ld(0x140005F00))]
    result = analyze([site("ObRegisterCallbacks", t, c(ob), c(ob + 0x900))], image.memory())
    (reg,) = result.registrations
    assert [cb.address for cb in reg.callbacks] == [t + 0x10]
    assert any("also stored at run time from the global at 0x140005f00" in u for u in reg.unresolved)


def test_every_field_source_is_handled():
    """Each source the decoders can produce yields a callback, an unresolved entry, or is a NULL field."""
    from kernel_callback_inventory.core.inventory import _Analysis
    from kernel_callback_inventory.core.model import Registration

    samples = {
        "static": Field(0x1000), "runtime": Field(0x1000, "runtime"),
        "runtime-composed": Field(0x1000, "runtime-composed", widths=(4,)),
        "runtime-load": Field(None, "runtime-load", 0x5000), "runtime-unknown": Field(None, "runtime-unknown"),
        "runtime-ambiguous": Field(None, "runtime-ambiguous", static=0, candidates=(c(1), c(2))),
        "runtime-partial": Field(None, "runtime-partial", static=0, candidates=(UNK,), widths=(4,)),
    }
    assert set(samples) == set(FIELD_SOURCES)
    for source, value in samples.items():
        reg = Registration(site("FltRegisterFilter", 1), "minifilter", "minifilter")
        _Analysis._add_field(reg, "flt_unload", value, "")
        assert reg.callbacks or reg.unresolved, source
        if value.runtime and value.value is None:
            assert value.explain(), source
    with pytest.raises(ValueError):
        Field(1, "made-up")
    assert Field(None, "runtime-load").explain().endswith("an unknown address")
    assert Field(1).explain() == ""


def test_ob_runtime_operation_count_is_a_loss():
    image = Image()
    reg = image.rdata
    ob_registration(image, reg, operations=[(0, 1, image.text + 0x10, 0)], count=0)
    image.stores.append((reg + 2, 2, ld(0x140005F00)))
    decoded = decode_ob_registration(image.memory(), reg)
    assert decoded.operations == [] and decoded.losses
    assert not any("is 0" in n for n in decoded.notes)
    assert "stored at run time from the global at 0x140005f00" in decoded.losses[0]
    result = analyze([site("ObRegisterCallbacks", image.text, c(reg), c(reg + 0x900))], image.memory())
    assert result.partial and any("OperationRegistrationCount" in w for w in result.warnings)
    image.stores[-1] = (reg + 2, 2, c(1))  # a resolved run-time count is decoded
    assert len(decode_ob_registration(image.memory(), reg).operations) == 1
    image.stores += [(reg, 2, UNK), (reg + 32, 8, UNK)]
    decoded = decode_ob_registration(image.memory(), reg)
    assert any("Version is stored at run time" in n for n in decoded.notes)
    assert any("OperationRegistration is not a static pointer (it is stored" in n for n in decoded.losses)


def test_runtime_flags_and_pointers_are_noted():
    image = Image()
    reg = image.rdata
    flt_registration(image, reg, operations=[(0, 0, image.text, 0)])
    image.stores += [(reg + 4, 4, UNK), (reg + 16, 8, ld(0x140005F00))]
    result = analyze([site("FltRegisterFilter", image.text, UNK, c(reg), c(image.data_section))], image.memory())
    (flt,) = result.registrations
    assert any("Flags is stored at run time" in n for n in flt.notes)
    assert result.partial and any("OperationRegistration is set at run time and is not decoded (it is stored" in w for w in result.warnings)
    callout = image.data_section
    wfp_callout(image, callout, classify=image.text)
    image.stores.append((callout + 16, 4, ld(0x140005F00)))
    result = analyze([site("FwpsCalloutRegister3", image.text, UNK, c(callout), UNK)], image.memory())
    assert any("flags is stored at run time" in n for n in result.registrations[0].notes)


def test_width_mismatch_is_never_silent():
    image = Image()
    base = image.data_section
    image.ptr(base, 0x1111)
    image.stores += [(base, 4, c(0x2222)),                       # narrower constant: assembled
                     (base + 8, 4, ld(0x140005F00)),             # narrower load: partial
                     (base + 16, 2, c(1)), (base + 16, 4, c(2)),  # overlapping: partial
                     (base + 24, 16, c(0)),                      # wider constant covering two fields
                     (base + 0x40, 0, c(1)),                     # zero width: ignored
                     (base + 0x40, 200, c(1))]                   # over-wide: a recorded loss
    memory = image.memory()
    overlay = memory.overlay(base, 0x48)
    reader = memory.reader(base, 0x48)
    composed = memory.field(reader, 0, 8, overlay)
    assert (composed.value, composed.source, composed.static) == (0x2222, "runtime-composed", 0x1111)
    partial = memory.field(reader, 8, 8, overlay)
    assert partial.value is None and partial.source == "runtime-partial" and partial.candidates == (ld(0x140005F00),)
    assert "4-byte stores" in partial.explain()
    assert memory.field(reader, 16, 8, overlay).source == "runtime-partial"
    wide = memory.field(reader, 32, 8, overlay)
    assert (wide.value, wide.source, wide.widths) == (0, "runtime-composed", (16,))
    assert memory.field(reader, 0x40, 8, overlay).source == "static"
    assert any("200-byte run-time store" in loss for loss in memory.losses)
    big = Image(little=False)
    big.stores.append((big.data_section, 4, c(0xAABBCCDD)))
    m = big.memory()
    field = m.field(m.reader(big.data_section, 8), 0, 8, m.overlay(big.data_section, 8))
    assert field.value == 0xAABBCCDD00000000


def test_ambiguous_field_values_and_explain():
    image = Image()
    base = image.data_section
    image.ptr(base, 0x1234)
    image.stores += [(base, 8, c(1)), (base, 8, c(2)), (base, 8, c(1))]
    memory = image.memory()
    field = memory.field(memory.reader(base, 8), 0, 8, memory.overlay(base, 8))
    assert field.value is None and field.static == 0x1234 and field.candidates == (c(1), c(2))
    assert field.explain() == "is stored at run time with 2 different values (0x1, 0x2)"
    assert not field.resolved and Field(0).resolved
    assert isinstance(ArgValue(), ArgValue) and list(itertools.islice(FIELD_SOURCES, 1)) == ["static"]


# the image value is never dropped


def _single_stores(t):
    """Run-time stores whose order relative to the registration is unknown, one kind each."""
    return {
        "single-null": lambda a: [(a, 8, c(0))],
        "single-other": lambda a: [(a, 8, c(t + 0x200))],
        "single-load": lambda a: [(a, 8, ld(0x140005F00))],
        "single-unknown": lambda a: [(a, 8, UNK)],
        "single-stack": lambda a: [(a, 8, STACK)],
        "composed": lambda a: [(a, 4, c((t + 0x40) & 0xFFFFFFFF)), (a + 4, 4, c((t + 0x40) >> 32))],
        "partial": lambda a: [(a, 4, UNK), (a + 4, 4, c(0))],
        "wide": lambda a: [(a - 8, 16, UNK)],
    }


@pytest.mark.parametrize("injection", sorted(_single_stores(0)))
@pytest.mark.parametrize("target", sorted(TARGETS))
def test_a_routine_in_the_image_is_never_dropped_by_a_run_time_store(target, injection):
    """Property: a non-zero callback in the image stays listed (source static, with a note) whatever one store does.

    Whether the store runs before or after the registration is not known statically
    (it may be conditional), so treating it as the only value would hide a callback
    that is present in the image.
    """
    image = Image()
    t = image.text
    static = t + 0x60
    sites, address = TARGETS[target](image, static)
    image.stores += _single_stores(t)[injection](address)
    result = analyze(sites, image.memory())
    (reg,) = result.registrations
    assert any(cb.address == static and cb.source == "static" for cb in reg.callbacks), (target, injection)
    assert any(f"{static:#x} in the image" in n and "not known" in n for n in reg.notes), reg.notes


def test_a_single_null_or_other_store_keeps_the_image_callback_issue_repro():
    """The inspection repro: one run-time store into gOps[0].PreOperation used to erase the image callback."""
    for stored, expected in ((c(0), "is set to NULL at run time"), (None, "is set to 0x140001200 at run time")):
        im = Image()
        t, ds = im.text, im.data_section
        ob_registration(im, ds, operations=[(0, 1, t + 0x100, 0)])
        im.stores.append((ds + 0x100 + 16, 8, stored if stored is not None else c(t + 0x200)))
        result = analyze([site("ObRegisterCallbacks", t, c(ds), c(ds + 0x900))], im.memory())
        (reg,) = result.registrations
        listed = {(cb.address, cb.source) for cb in reg.callbacks}
        assert (t + 0x100, "static") in listed
        if stored is None:
            assert (t + 0x200, "runtime") in listed
        else:
            assert listed == {(t + 0x100, "static")}
        assert any(expected in n and f"{t + 0x100:#x} in the image" in n for n in reg.notes), reg.notes


def test_an_unchanged_or_null_image_value_adds_nothing():
    im = Image()
    t, ds = im.text, im.data_section
    ob_registration(im, ds, operations=[(0, 1, t + 0x100, 0)])
    im.stores.append((ds + 0x100 + 16, 8, c(t + 0x100)))  # the same routine again: no second entry, no note
    (reg,) = analyze([site("ObRegisterCallbacks", t, c(ds), c(ds + 0x900))], im.memory()).registrations
    assert [cb.address for cb in reg.callbacks] == [t + 0x100]
    assert not any("in the image and" in n for n in reg.notes)
