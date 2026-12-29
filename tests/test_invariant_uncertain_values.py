"""Values that may or may not apply: a run-time store never silently replaces an image value.

Invariants (asserted over every byte of every decoded structure, so a new control field
cannot hide):

* a constant store into ANY byte of a decoded structure never drops a callback the image
  holds (unless the analysis reports a loss and marks the inventory partial);
* a store never creates a new plain fact: every callback that is not in the baseline is
  marked (a run-time source, or the "possible" reason), and the reports mark it too;
* a control value (an array count, an array pointer, a terminator, a callout key) that
  code sets to another constant than the image's is followed both ways, its entries are
  conditional, and a warning plus an unresolved item name both values;
* only confirmed callbacks name, type or create functions.
"""

from __future__ import annotations

import json

import pytest

from builders import UNK, Image, c, flt_registration, guid_bytes, ob_registration, site, wfp_callout
from kernel_callback_inventory.core.inventory import CONDITIONAL_KEY, RUNTIME_TEXT, analyze
from kernel_callback_inventory.core.model import CallbackRef, Field, is_confirmed, is_fact
from kernel_callback_inventory.core.naming import UNCONFIRMED_NOTE, plan_functions
from kernel_callback_inventory.core.ntstructs import read_guid, read_object_attributes_name
from kernel_callback_inventory.core.report import POSSIBLE_TEXT, markdown_report, plaintext_report, to_json
from test_invariant_provenance import BUILDERS, _analyze


def _callbacks(inventory):
    return {(cb.role, cb.address) for reg in inventory.registrations for cb in reg.callbacks}


def _facts(inventory):
    return {(cb.role, cb.address) for reg in inventory.registrations for cb in reg.callbacks if is_fact(cb)}


# the sweep over every byte


@pytest.mark.parametrize("pointer_size", [8, 4])
@pytest.mark.parametrize("build", BUILDERS, ids=[b.__name__[1:] for b in BUILDERS])
def test_no_store_drops_an_image_callback_or_creates_a_fact(build, pointer_size):
    baseline, regions, _image = _analyze(build, pointer_size)
    listed, facts = _callbacks(baseline), _facts(baseline)
    assert listed and facts == listed  # the baseline holds plain facts only
    checked = followed = 0
    for start, length in regions:
        for width in (1, 2, 4, 8):
            for offset in range(0, length - width + 1, width):
                at = start + offset
                if build.__name__ == "_flt" and at in range(start + 2, start + 4) and start == regions[0][0]:
                    continue  # a run-time FLT Version outside 0x02xx rejects the structure (test_core_runtime_scalars)
                for value in (c(0x5A5A5A5A5A5A5A5A & ((1 << (8 * width)) - 1)), c(0x80), c(0xFFFF), c(1), c(0)):
                    result, _regions, _image = _analyze(build, pointer_size, [(at, width, value)])
                    checked += 1
                    shown = _callbacks(result)
                    if not result.partial:
                        assert listed <= shown, (build.__name__, hex(at), width, value, listed - shown)
                    assert _facts(result) <= facts, (build.__name__, hex(at), width, value)
                    for reg in result.registrations:
                        for cb in reg.callbacks:
                            if (cb.role, cb.address) not in facts:
                                assert not is_fact(cb), (build.__name__, hex(at), cb)
                    followed += any(CONDITIONAL_KEY in json.dumps(r.details) for r in result.registrations)
    assert checked > 100
    assert followed > 0 or build.__name__ == "_wfp"  # a callout has no array (its key: the next tests)


def test_every_possible_callback_is_marked_in_every_rendering():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0), (0, 1, t + 0x20, 0)])
    image.stores.append((r + 2, 2, c(1)))
    inventory = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory())
    (reg,) = inventory.registrations
    possible = [cb for cb in reg.callbacks if cb.uncertain]
    assert [cb.address for cb in possible] == [t + 0x20]
    markdown, plain = markdown_report(inventory, "r"), plaintext_report(inventory, "r")
    assert f"({POSSIBLE_TEXT}) {t + 0x20:#x}" in markdown and f"{POSSIBLE_TEXT}: entry 1" in plain
    (record,) = [cb for cb in to_json(inventory)["registrations"][0]["callbacks"] if cb["address"] == t + 0x20]
    assert record["uncertain"].startswith("entry 1 is used only if OperationRegistrationCount")
    assert "uncertain" not in to_json(inventory)["registrations"][0]["callbacks"][0]


# the inspection repros


def test_ob_count_stored_at_run_time_keeps_the_image_entries():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0), (0, 1, t + 0x20, 0)])
    image.stores.append((r + 2, 2, c(1)))
    result = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory())
    (reg,) = result.registrations
    assert [(cb.address, bool(cb.uncertain)) for cb in reg.callbacks] == [(t + 0x10, False), (t + 0x20, True)]
    first, second = reg.details["Operations"]
    assert CONDITIONAL_KEY not in first and "OperationRegistrationCount" in second[CONDITIONAL_KEY]
    assert any("is set to 0x1 at run time and holds 0x2 in the image" in u for u in reg.unresolved)
    assert any(w.startswith("ObRegisterCallbacks at") and "holds 0x2 in the image" in w for w in result.warnings)
    assert not result.partial  # nothing was dropped: both values are followed


def test_ob_operations_pointer_replaced_at_run_time_keeps_the_image_array():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, t + 0x18)])
    other = image.rdata + 0x800
    image.ptr(other + 16, t + 0x30)
    image.u32(other + 8, 1)
    image.stores.append((r + 32, 8, c(other)))
    (reg,) = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory()).registrations
    assert {cb.address for cb in reg.callbacks} == {t + 0x10, t + 0x18, t + 0x30}
    assert all(cb.uncertain for cb in reg.callbacks)
    assert all(CONDITIONAL_KEY in entry for entry in reg.details["Operations"])
    assert any("OperationRegistration is set to" in u and "in the image" in u for u in reg.unresolved)


def test_flt_terminator_stored_at_run_time_keeps_the_later_entries():
    image = Image()
    t, r = image.text, image.rdata
    flt_registration(image, r, operations=[(0, 0, t + 0x10, 0), (3, 0, t + 0x20, t + 0x28)],
                     contexts=[(1, 0, t + 0x40, 0x10, b"Tag1", 0, 0), (2, 0, t + 0x50, 0x10, b"Tag2", 0, 0)])
    image.stores += [(r + 0x100 + 32, 1, c(0x80)), (r + 0x600 + 56, 2, c(0xFFFF))]
    (reg,) = analyze([site("FltRegisterFilter", t, UNK, c(r), c(image.data_section))], image.memory()).registrations
    shown = {cb.address: cb for cb in reg.callbacks}
    assert {t + 0x10, t + 0x20, t + 0x28, t + 0x40, t + 0x50} <= set(shown)
    assert not shown[t + 0x10].uncertain and not shown[t + 0x40].uncertain
    assert shown[t + 0x20].uncertain and shown[t + 0x28].uncertain and shown[t + 0x50].uncertain
    assert reg.details["Operations"][1]["MajorFunction"] == "IRP_MJ_READ"
    assert CONDITIONAL_KEY in reg.details["Operations"][1] and CONDITIONAL_KEY in reg.details["Contexts"][1]
    assert sum("array terminator" not in u and "in the image" in u for u in reg.unresolved) == 2


def test_flt_array_pointers_replaced_at_run_time_keep_the_image_arrays():
    image = Image()
    t, r = image.text, image.rdata
    flt_registration(image, r, operations=[(0, 0, t + 0x10, 0)], contexts=[(1, 0, t + 0x40, 0x10, b"Tag1", 0, 0)])
    elsewhere = image.data_section + 0x100
    image.put(elsewhere, bytes([0x80]))  # an empty operation array at run time
    image.stores += [(r + 16, 8, c(elsewhere)), (r + 8, 8, c(0))]
    (reg,) = analyze([site("FltRegisterFilter", t, UNK, c(r), c(image.data_section))], image.memory()).registrations
    shown = {cb.address: cb for cb in reg.callbacks}
    assert shown[t + 0x10].uncertain and shown[t + 0x40].uncertain
    assert any("ContextRegistration is set to 0x0 at run time" in u for u in reg.unresolved)


def test_a_run_time_callout_key_keeps_the_image_key_as_an_alternative():
    image = Image()
    t, callout = image.text, image.rdata
    wfp_callout(image, callout, classify=t + 0x50)
    image.stores += [(callout, 8, c(1)), (callout + 8, 8, c(2))]
    image.put(image.rdata + 0x300, guid_bytes("{11111111-2222-3333-4455-66778899AABB}"))
    sites = [site("FwpsCalloutRegister3", t, UNK, c(callout), UNK),
             site("FwpsCalloutUnregisterByKey0", t + 0x10, c(image.rdata + 0x300))]
    result = analyze(sites, image.memory())
    (reg,) = result.registrations
    assert ("guid", "{11111111-2222-3333-4455-66778899AABB}") in reg.identities
    assert reg.status == "undetermined" and "may be registered with the callout key" in reg.status_reason
    assert any("the image holds {11111111-2222-3333-4455-66778899AABB}" in n for n in reg.notes)
    # A handle slot that an unregistration names confirms the pairing whatever the key.
    slot = image.data_section + 0x40
    sites = [site("FwpsCalloutRegister3", t, UNK, c(callout), c(slot)),
             site("FwpsCalloutUnregisterById0", t + 0x10, ArgLoad(slot))]
    (reg,) = analyze(sites, image.memory()).registrations
    assert reg.status == "paired"


def ArgLoad(address):  # noqa: N802 - mirrors builders.ld
    from builders import ld

    return ld(address)


def test_a_callback_object_name_set_at_run_time_is_marked_with_the_image_name():
    image = Image()
    attributes, other = image.data_section + 0x100, image.rdata + 0x300
    image.u32(attributes, 48)
    image.ptr(attributes + 16, image.rdata + 0x200)
    image.unicode_string(image.rdata + 0x200, "\\Callback\\Image", image.rdata + 0x240)
    image.unicode_string(other, "\\Callback\\Other", other + 0x40)
    image.stores.append((attributes + 16, 8, c(other)))
    sites = [site("ExCreateCallback", 0x20, c(image.data_section), c(attributes), c(0), c(1)),
             site("ExRegisterCallback", 0x30, ArgLoad(image.data_section), c(image.text), c(0))]
    result = analyze(sites, image.memory())
    (record,) = result.callback_objects
    assert record["name"] == f"\\Callback\\Other {RUNTIME_TEXT}"
    assert any("'\\\\Callback\\\\Image'" in n for n in record["notes"])
    assert result.registrations[0].details["CallbackObject"] == record["name"]
    assert any("the image holds" in n for n in result.registrations[0].notes)


def test_an_all_zero_object_name_is_unresolved_never_empty():
    image = Image()
    attributes = image.rdata + 0x100
    image.u32(attributes, 48)
    image.ptr(attributes + 16, image.data_section + 0x40)  # a zero UNICODE_STRING filled at run time by a copy
    with pytest.raises(Exception, match="all zero"):
        read_object_attributes_name(image.memory(), attributes)
    sites = [site("ExCreateCallback", 0x20, c(image.data_section), c(attributes), c(0), c(1))]
    result = analyze(sites, image.memory(writable=lambda a: True))
    assert result.callback_objects[0]["name"] is None and result.partial
    image.u16(image.data_section + 0x42, 2)  # MaximumLength 2, Length 0: an empty name, which no object has
    with pytest.raises(Exception, match="empty string"):
        read_object_attributes_name(image.memory(), attributes)


def test_a_run_time_ob_altitude_note_names_the_image_value():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0)])
    image.utf16z(r + 0x700, "999999")
    image.stores.append((r + 16, 8, c(r + 0x700)))
    (reg,) = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory()).registrations
    assert reg.details["Altitude"] == f"999999 {RUNTIME_TEXT}"
    assert any("'999999' is shown and the image holds '321000'" in n for n in reg.notes)


def test_a_guid_stored_at_run_time_is_unresolved_without_writability():
    image = Image()
    image.put(image.rdata, guid_bytes("{00010203-0405-0607-0809-0A0B0C0D0E0F}"))
    image.stores.append((image.rdata, 2, c(0xDEAD)))
    with pytest.raises(Exception, match="written at run time"):
        read_guid(image.memory(), image.rdata)
    assert read_guid(image.memory(writable=lambda a: False), image.rdata).startswith("{00010203")


# only confirmed callbacks are named


def test_possible_callbacks_never_name_or_type_a_function():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0), (0, 1, t + 0x20, 0)])
    image.stores += [(r + 2, 2, c(1)), (r + 0x100 + 16, 8, c(t + 0x30)), (r + 0x100 + 16, 8, c(t + 0x40))]
    inventory = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory())
    plans = {plan.address: plan for plan in plan_functions(inventory, lambda address: None)}
    for address in (t + 0x10, t + 0x20, t + 0x30, t + 0x40):  # image value, conditional entry, ambiguous stores
        assert not plans[address].confirmed and plans[address].new_name is None, hex(address)
        assert plans[address].prototype_role is None and UNCONFIRMED_NOTE in plans[address].notes
    assert not is_confirmed(CallbackRef("ob_pre", 1, source="runtime-ambiguous"))
    assert is_confirmed(CallbackRef("ob_pre", 1, source="runtime")) and not is_fact(CallbackRef("ob_pre", 1, "",
                                                                                                "runtime"))
    assert Field(5, "runtime", static=5).possible() == (5,) and Field(5, "runtime", static=7).possible() == (5, 7)
    assert Field(None, "runtime-load").possible() is None


def test_a_cm_altitude_replaced_at_run_time_is_marked_with_the_image_value():
    image = Image()
    t, alt = image.text, image.data_section + 0x40
    image.unicode_string(alt, "385200", image.rdata + 0x280)
    image.utf16z(image.rdata + 0x300, "999999")
    image.stores.append((alt + 8, 8, c(image.rdata + 0x300)))
    (reg,) = analyze([site("CmRegisterCallbackEx", t, c(t + 0x10), c(alt), UNK, UNK, c(0x5000), UNK)],
                     image.memory()).registrations
    assert reg.details["Altitude"] == f"999999 {RUNTIME_TEXT}"
    assert any("'999999' is shown and the image holds '385200'" in n for n in reg.notes)
