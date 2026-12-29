"""Fact provenance: no value is shown as a plain fact unless it is static image bytes nobody overwrites.

Invariants, asserted over every byte of every decoded structure rather than a list of
known fields (so a new field cannot hide):

* a run-time store into ANY bytes of a decoded structure either changes nothing the
  report shows, or adds a run-time mark (the ``SetAtRunTime`` marker, a callback with a
  run-time source, an unresolved entry or a note that says "run time");
* when the caller says which memory is writable, every decoded structure carries
  ``details["ImageMemory"]``, every callback read from writable (or not known) memory
  has the source ``image-writable`` and a note says why, and a text read from writable
  memory is marked;
* a text (a string, a GUID) that code writes at run time is unresolved, never the image
  text;
* a name is never derived from a run-time value (an IRP major function stored at run
  time does not name a filter callback).
"""

from __future__ import annotations

import json

import pytest

from builders import STACK, UNK, Image, c, flt_registration, guid_bytes, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory.core.inventory import (MEMORY_KEY, RUNTIME_KEY, UNRESOLVED_RUNTIME, WRITABLE_SOURCE,
                                                      WRITABLE_TEXT, analyze)
from kernel_callback_inventory.core.memory import Memory
from kernel_callback_inventory.core.model import ArgValue
from kernel_callback_inventory.core.naming import plan_functions
from kernel_callback_inventory.core.ntstructs import read_ascii_z, read_guid, read_utf16_z
from kernel_callback_inventory.core.report import markdown_report, to_json


def _ob(image):
    t, reg = image.text, image.data_section
    ob_registration(image, reg, operations=[(0, 1, t + 0x10, t + 0x18)])
    wide = image.pointer_size == 8
    regions = [(reg, 40 if wide else 20), (reg + 0x100, 32 if wide else 16)]
    return regions, [site("ObRegisterCallbacks", t, c(reg), c(reg + 0x900))]


def _flt(image):
    t, reg = image.text, image.rdata
    flt_registration(image, reg, callbacks={"flt_unload": t + 0x20}, operations=[(3, 1, t + 0x30, t + 0x38)],
                     contexts=[(1, 0, t + 0x40, 0x10, b"Tag1", t + 0x48, 0)])
    wide = image.pointer_size == 8
    op, ctx = (32, 56) if wide else (20, 28)
    regions = [(reg, 112 if wide else 60), (reg + 0x100, 2 * op), (reg + 0x600, ctx + 2)]
    return regions, [site("FltRegisterFilter", t, UNK, c(reg), c(image.data_section))]


def _wfp(image):
    t, callout = image.text, image.rdata
    wfp_callout(image, callout, classify=t + 0x50, notify=t + 0x58, flags=1)
    return [(callout, 48 if image.pointer_size == 8 else 32)], [
        site("FwpsCalloutRegister3", t, UNK, c(callout), c(image.data_section))]


BUILDERS = [_ob, _flt, _wfp]


def _render(inventory):
    """What the report shows as values (callback sources and run-time marks are compared separately)."""
    plans = plan_functions(inventory, lambda address: None)
    data = to_json(inventory, plans)
    shown = []
    for reg in data["registrations"]:
        details = {k: v for k, v in reg["details"].items() if k != RUNTIME_KEY}
        for value in details.values():
            if isinstance(value, list):
                for entry in value:
                    if isinstance(entry, dict):
                        entry.pop(RUNTIME_KEY, None)
        shown.append((sorted((cb["role"], cb["address"], cb["detail"]) for cb in reg["callbacks"]),
                      json.dumps(details, sort_keys=True, default=str)))
    shown.append(sorted((f["address"], f["name"]) for f in data["functions"]))
    return shown


def _marks(inventory):
    """How many run-time marks the inventory carries (markers, run-time callback sources, unresolved, notes)."""
    total = sum(w.count("run time") for w in inventory.warnings)
    for reg in inventory.registrations:
        text = json.dumps(reg.details, default=str)
        total += text.count(RUNTIME_KEY) + text.count("run time") + len(reg.unresolved)
        total += sum(cb.source != "static" for cb in reg.callbacks)
        total += sum(note.count("run time") + note.count("run-time") for note in reg.notes)
    return total


def _analyze(build, pointer_size, stores=(), writable=None):
    image = Image(pointer_size)
    regions, sites = build(image)
    image.stores += list(stores)
    memory = Memory(image.read, pointer_size=pointer_size,
                    stores=lambda a, n: [s for s in image.stores if a <= s[0] < a + n], writable=writable)
    return analyze(sites, memory, lambda address: f"sym_{address:x}"), regions, image


@pytest.mark.parametrize("pointer_size", [8, 4])
@pytest.mark.parametrize("build", BUILDERS, ids=[b.__name__[1:] for b in BUILDERS])
def test_a_run_time_store_into_any_byte_is_never_shown_as_a_plain_fact(build, pointer_size):
    baseline, regions, _image = _analyze(build, pointer_size)
    shown, marks = _render(baseline), _marks(baseline)
    checked = changed = 0
    for start, length in regions:
        for width in (1, 2, 4, 8):
            for offset in range(0, length - width + 1, width):
                for value in (c(0x5A5A5A5A5A5A5A5A & ((1 << (8 * width)) - 1)), UNK):
                    result, _regions, _image = _analyze(build, pointer_size, [(start + offset, width, value)])
                    checked += 1
                    if _render(result) == shown:
                        continue
                    changed += 1
                    assert _marks(result) > marks, (build.__name__, hex(start + offset), width, value)
    assert checked > 100 and changed > 10  # the sweep really exercises the decoders


@pytest.mark.parametrize("build", BUILDERS, ids=[b.__name__[1:] for b in BUILDERS])
def test_every_decoded_structure_states_its_memory(build):
    for writable, text in ((lambda a: False, "read-only"), (lambda a: True, "writable"), (lambda a: None, "not known")):
        inventory, _regions, _image = _analyze(build, 8, writable=writable)
        (reg,) = inventory.registrations
        assert reg.details[MEMORY_KEY].startswith(text)
        static = [cb for cb in reg.callbacks if cb.source == "static"]
        if text == "read-only":
            assert static and not any(cb.source == WRITABLE_SOURCE for cb in reg.callbacks)
            assert not any("writable memory" in n for n in reg.notes)
        else:
            assert not static and any(cb.source == WRITABLE_SOURCE for cb in reg.callbacks)
            assert any("may change them at run time" in n for n in reg.notes)
    inventory, _regions, _image = _analyze(build, 8)
    assert MEMORY_KEY not in inventory.registrations[0].details  # no writability given: no claim either way


def test_a_failing_writability_check_is_unknown_and_reported():
    def broken(address):
        raise RuntimeError("no segments")

    inventory, _regions, _image = _analyze(_ob, 8, writable=broken)
    (reg,) = inventory.registrations
    assert reg.details[MEMORY_KEY].startswith("not known") and inventory.partial
    assert any("could not be read (no segments)" in w for w in inventory.warnings)


def test_texts_in_writable_memory_are_marked_and_still_pair():
    image = Image()
    t, alt, key = image.text, image.data_section + 0x200, image.rdata + 0x300
    image.unicode_string(alt, "385200", image.rdata + 0x280)
    image.put(key, guid_bytes("{11111111-2222-3333-4455-66778899AABB}"))
    wfp_callout(image, image.data_section, key="{11111111-2222-3333-4455-66778899AABB}", classify=t + 0x50)
    sites = [site("CmRegisterCallbackEx", t, c(t + 0x20), c(alt), UNK, UNK, c(image.data_section + 0x900)),
             site("FwpsCalloutRegister0", t + 0x10, UNK, c(image.data_section), c(image.data_section + 0x980)),
             site("FwpsCalloutUnregisterByKey0", t + 0x20, c(key))]
    data = image.data_section
    memory = Memory(image.read, stores=lambda a, n: [], writable=lambda a: data <= a < data + 0x1000)
    inventory = analyze(sites, memory)
    cm, wfp = inventory.registrations
    assert cm.details["Altitude"] == f"385200 {WRITABLE_TEXT}"
    assert any(n.startswith("Altitude is read from writable memory") for n in cm.notes)
    assert wfp.status == "paired"  # the key is read-only here; a writable mark never breaks an identity
    memory = Memory(image.read, stores=lambda a, n: [], writable=lambda a: True)
    inventory = analyze(sites, memory)
    (unreg,) = inventory.unregistrations
    assert unreg.identity == ("guid", "{11111111-2222-3333-4455-66778899AABB}")
    assert any("calloutKey is read from writable memory" in n for n in unreg.notes)


def test_a_text_written_at_run_time_is_never_the_image_text():
    image = Image()
    text, guid, ascii_text = image.data_section, image.data_section + 0x100, image.data_section + 0x200
    image.utf16z(text, "\\Callback\\X")
    image.put(guid, guid_bytes("{11111111-2222-3333-4455-66778899AABB}"))
    image.put(ascii_text, b"Component\x00")
    image.stores += [(text + 2, 2, c(0x41)), (guid + 4, 4, UNK), (ascii_text, 1, c(0x42))]
    stores = lambda a, n: [s for s in image.stores if a <= s[0] < a + n]  # noqa: E731
    memory = Memory(image.read, stores=stores, writable=lambda a: True)
    for read, where in ((lambda: read_utf16_z(memory, text), "wide"), (lambda: read_guid(memory, guid), "guid"),
                        (lambda: read_ascii_z(memory, ascii_text), "ascii")):
        with pytest.raises(Exception, match="written at run time"):
            read()
    read_only = Memory(image.read, stores=stores, writable=lambda a: False)  # read-only memory: no store can run
    assert read_utf16_z(read_only, text) == "\\Callback\\X"


def test_a_run_time_major_function_never_names_a_callback():
    image = Image()
    t, reg = image.text, image.rdata
    flt_registration(image, reg, operations=[(0, 0, t + 0x30, 0)])
    image.stores.append((reg + 0x100, 1, c(3)))  # code stores IRP_MJ_READ over the image's IRP_MJ_CREATE
    memory = image.memory()
    inventory = analyze([site("FltRegisterFilter", t, UNK, c(reg), c(image.data_section))], memory)
    (plan,) = plan_functions(inventory, lambda address: None)
    assert plan.new_name == f"FltPreOperation_{t + 0x30:X}"  # the generic stem, not FltPreRead / FltPreCreate
    (reg_record,) = inventory.registrations
    assert reg_record.callbacks[0].detail == "IRP_MJ_READ (set at run time)"
    assert reg_record.details["Operations"][0][RUNTIME_KEY] == ["MajorFunction"]


# every shown field, entry by entry

#: Words that mark a shown value as not a plain image fact.
_MARKED_WORDS = ("run time", "unresolved", "writable")
#: Header fields whose run-time value moves or resizes a decoded array (its entries are then not compared one by one).
_ARRAY_KEYS = {"OperationRegistration", "ContextRegistration", "OperationRegistrationCount"}
#: The details keys that hold decoded arrays of entries.
_ARRAYS = ("Operations", "Contexts")


def _entries(details):
    """(path, dict): the registration's details and every decoded entry under them (operations, contexts)."""
    yield (), details
    for key, value in details.items():
        if isinstance(value, list):
            for index, entry in enumerate(value):
                if isinstance(entry, dict):
                    yield (key, index), entry


def _unmarked_changes(before, after):
    """Every shown value that a run-time store changed without a mark in its own entry (or its own text)."""
    old_entries = dict(_entries(before))
    moved = bool(set(after.get(RUNTIME_KEY, ())) & _ARRAY_KEYS)
    found = []
    for path, entry in _entries(after):
        if path not in old_entries or (path and moved):
            continue
        old = old_entries[path]
        marked = entry.get(RUNTIME_KEY, ())
        for key, value in entry.items():
            if key in (RUNTIME_KEY, MEMORY_KEY) or (not path and key in _ARRAYS):
                continue  # the arrays are compared entry by entry; their length by the sweep above
            if old.get(key) == value or key in marked or any(word in str(value) for word in _MARKED_WORDS):
                continue
            found.append((path, key, old.get(key), value))
    return found


#: Stored values: a constant wider than any field, an unresolved value, a global and two different constants.
_SWEEP_VALUES = (
    ("wide", lambda at, width: [(at, width, c((1 << 72) | 0x5A5A5A5A5A5A5A5A))]),
    ("unknown", lambda at, width: [(at, width, UNK)]),
    ("global", lambda at, width: [(at, width, ArgValue("load", 0x140005F00))]),
    ("ambiguous", lambda at, width: [(at, width, c(0x11)), (at, width, c(0x22))]),
)


@pytest.mark.parametrize("pointer_size", [8, 4])
@pytest.mark.parametrize("build", BUILDERS, ids=[b.__name__[1:] for b in BUILDERS])
def test_every_shown_value_changed_by_a_store_is_marked_in_its_own_entry(build, pointer_size):
    """The per-entry invariant: no decoded field (header, operation or context entry) shows a run-time or
    unresolved value as a plain fact, whatever byte is stored into and whatever is stored (wide constants
    included: they never raise and are truncated to the store)."""
    baseline, regions, _image = _analyze(build, pointer_size)
    (before,) = baseline.registrations
    checked = changed = 0
    for start, length in regions:
        for width in (1, 2, 4, 8):
            for offset in range(0, length - width + 1, width):
                for _name, make in _SWEEP_VALUES:
                    result, _regions, _image = _analyze(build, pointer_size, make(start + offset, width))
                    assert not any("internal error" in w for w in result.warnings), result.warnings
                    (after,) = result.registrations
                    checked += 1
                    unmarked = _unmarked_changes(before.details, after.details)
                    assert not unmarked, (build.__name__, hex(start + offset), width, _name, unmarked)
                    changed += after.details != before.details
    assert checked > 200 and changed > 20


def test_a_constant_wider_than_its_store_is_truncated_never_raised():
    """The inspection repros: a 4-byte store of ``low.d(address)`` and an 8-byte store of a 65-bit sum."""
    image = Image()
    t = image.text
    flt_registration(image, image.rdata, contexts=[(1, 0, t + 0x40, 0x10, b"Tag1", 0, 0)])
    image.stores.append((image.rdata + 0x600 + 24, 4, c(0x140001234)))
    result = analyze([site("FltRegisterFilter", t, UNK, c(image.rdata), c(image.data_section))], image.memory())
    (context,) = result.registrations[0].details["Contexts"]
    assert context["PoolTag"] == "4..@"  # 0x40001234: the four bytes the store writes (34 12 00 40)
    assert context[RUNTIME_KEY] == ["PoolTag"] and not result.partial

    image = Image()
    key = image.rdata
    wfp_callout(image, key, classify=t + 0x50)
    image.stores += [(key, 8, c((1 << 64) + 5)), (key + 8, 8, c((1 << 70) | 7))]
    result = analyze([site("FwpsCalloutRegister3", t, UNK, c(key), c(image.data_section))], image.memory())
    (reg,) = result.registrations
    assert reg.details["calloutKey"] == "{00000005-0000-0000-0700-000000000000}"
    assert "calloutKey" in reg.details[RUNTIME_KEY]

    image = Image()
    ob_registration(image, image.rdata, operations=[(0, 1, t + 0x10, 0)])
    image.stores.append((image.rdata, 2, c(0x140000100)))
    result = analyze([site("ObRegisterCallbacks", t, c(image.rdata), c(image.data_section))], image.memory())
    (reg,) = result.registrations
    assert reg.details["Version"] == "0x0100" and reg.details[RUNTIME_KEY] == ["Version"]


def test_an_unresolved_count_or_version_is_never_shown_as_a_value():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0)])
    image.stores.append((r + 2, 2, UNK))
    (reg,) = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory()).registrations
    assert reg.details["OperationRegistrationCount"] == UNRESOLVED_RUNTIME and not reg.callbacks
    assert reg.details[RUNTIME_KEY] == ["OperationRegistrationCount"]
    assert any(u.startswith("OperationRegistrationCount is stored at run time") and "callbacks are unknown" in u
               for u in reg.unresolved)

    image = Image()
    flt_registration(image, r, version=0x0200, callbacks={"flt_unload": t + 0x20})
    image.stores.append((r + 2, 2, ld(image.data_section)))
    (reg,) = analyze([site("FltRegisterFilter", t, UNK, c(r), c(image.data_section))], image.memory()).registrations
    assert reg.details["Version"] == UNRESOLVED_RUNTIME and reg.details[RUNTIME_KEY] == ["Version"]
    assert any(u.startswith("Version is stored at run time from the global") and "0x0200 layout" in u
               for u in reg.unresolved)


def test_an_entry_callback_set_at_run_time_is_marked_in_its_entry():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0)])
    pre, post = r + 0x100 + 16, r + 0x100 + 24
    image.stores += [(pre, 8, c(t + 0x20)), (pre, 8, c(t + 0x30)), (post, 8, c(t + 0x40))]
    (reg,) = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory()).registrations
    (entry,) = reg.details["Operations"]
    assert entry["PreOperation"] == UNRESOLVED_RUNTIME  # never None, which reads as a NULL callback
    assert entry["PostOperation"] == f"{t + 0x40:#x}" and entry[RUNTIME_KEY] == ["PreOperation", "PostOperation"]
    text = markdown_report(analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory()), "r")
    assert "PreOperation none" not in text

    image = Image()
    flt_registration(image, r, operations=[(0, 0, t + 0x30, 0)])
    image.stores.append((r + 0x100 + 8, 8, UNK))
    (reg,) = analyze([site("FltRegisterFilter", t, UNK, c(r), c(image.data_section))], image.memory()).registrations
    (entry,) = reg.details["Operations"]
    assert entry["PreOperation"] == UNRESOLVED_RUNTIME and entry[RUNTIME_KEY] == ["PreOperation"]
    assert entry["PostOperation"] is None  # a NULL in the image that nobody stores into is NULL


# every byte read for a text decides its mark

def _texts_image():
    """One image with every kind of shown text; returns (image, sites, pieces) where pieces maps the image range
    of each part read for a text to the text it must mark."""
    image = Image()
    t, r, d = image.text, image.rdata, image.data_section
    image.unicode_string(r + 0x200, "385200", r + 0x280)                                  # Cm Altitude
    ob_registration(image, r + 0x400, operations=[(0, 1, t + 0x10, 0)])                  # OB Altitude at +8, +0x80
    image.u32(r + 0x700, 48)                                                              # OBJECT_ATTRIBUTES
    image.ptr(r + 0x700 + 16, r + 0x740)
    image.unicode_string(r + 0x740, "\\Callback\\Named", r + 0x780)
    image.utf16z(r + 0x900, "\\Callback\\Guess")                                          # guessed name
    image.put(r + 0xA00, b"Component\x00")
    image.put(r + 0xA80, guid_bytes("{11111111-2222-3333-4455-66778899AABB}"))
    wfp_callout(image, r + 0xB00, key="{AAAAAAAA-2222-3333-4455-66778899AABB}", classify=t + 0x50)
    sites = [site("CmRegisterCallbackEx", t, c(t + 0x20), c(r + 0x200), UNK, UNK, c(d + 0x900)),
             site("ObRegisterCallbacks", t + 1, c(r + 0x400), c(d + 0x908)),
             site("ExCreateCallback", t + 2, c(d + 0x10), c(r + 0x700), c(0), c(1)),
             site("RtlInitUnicodeString", t + 3, STACK, c(r + 0x900), start=0x140002000),
             site("ExCreateCallback", t + 4, c(d + 0x18), STACK, c(0), c(1), start=0x140002000),
             site("KeRegisterBugCheckCallback", t + 5, c(d + 0x20), c(t + 0x40), UNK, UNK, c(r + 0xA00)),
             site("PoRegisterPowerSettingCallback", t + 6, UNK, c(r + 0xA80), c(t + 0x60), UNK, c(d + 0x28)),
             site("FwpsCalloutRegister3", t + 7, UNK, c(r + 0xB00), c(d + 0x30))]

    def regs(result):
        return {reg.site.api: reg for reg in result.registrations}

    pieces = {
        "Cm UNICODE_STRING": ((r + 0x200, 16), lambda res: regs(res)["CmRegisterCallbackEx"].details["Altitude"]),
        "Cm Buffer": ((r + 0x280, 12), lambda res: regs(res)["CmRegisterCallbackEx"].details["Altitude"]),
        "OB Altitude UNICODE_STRING": ((r + 0x408, 16), lambda res: regs(res)["ObRegisterCallbacks"].details["Altitude"]),
        "OB Altitude Buffer": ((r + 0x480, 12), lambda res: regs(res)["ObRegisterCallbacks"].details["Altitude"]),
        "OBJECT_ATTRIBUTES": ((r + 0x700, 48), lambda res: res.callback_objects[0]["name"]),
        "ObjectName": ((r + 0x740, 16), lambda res: res.callback_objects[0]["name"]),
        "ObjectName Buffer": ((r + 0x780, 30), lambda res: res.callback_objects[0]["name"]),
        "guessed name": ((r + 0x900, 30), lambda res: res.callback_objects[1]["name"]),
        "Component": ((r + 0xA00, 10), lambda res: regs(res)["KeRegisterBugCheckCallback"].details["Component"]),
        "SettingGuid": ((r + 0xA80, 16),
                        lambda res: regs(res)["PoRegisterPowerSettingCallback"].details["SettingGuid"]),
        "calloutKey": ((r + 0xB00, 16), lambda res: regs(res)["FwpsCalloutRegister3"].details["calloutKey"]),
    }
    return image, sites, pieces


def test_a_text_is_marked_when_any_byte_read_for_it_may_change():
    """Per-byte provenance of every shown text: making only ONE part read for it writable (or not known) marks it,
    whichever part (the outer structure, the UNICODE_STRING, its Buffer, the ObjectName); all read-only marks none."""
    image, sites, pieces = _texts_image()
    clean = analyze(sites, image.memory(writable=lambda a: False))
    for name, (_range, shown) in pieces.items():
        assert WRITABLE_TEXT not in shown(clean), name
    for name, ((start, length), shown) in pieces.items():
        for verdict in (True, None):
            def writable(address, start=start, length=length, verdict=verdict):
                return verdict if start <= address < start + length else False

            result = analyze(sites, image.memory(writable=writable))
            assert shown(result).endswith(WRITABLE_TEXT), (name, verdict, shown(result))
            assert not result.partial or verdict is None, (name, result.warnings)


def test_ob_image_memory_covers_the_strings_it_points_to():
    image, sites, pieces = _texts_image()
    (start, length), _shown = pieces["OB Altitude Buffer"]
    result = analyze(sites, image.memory(writable=lambda a: start <= a < start + length))
    ob = next(reg for reg in result.registrations if reg.site.api == "ObRegisterCallbacks")
    assert ob.details[MEMORY_KEY].startswith("writable")
    assert all(cb.source == "static" for cb in ob.callbacks)  # the operation entries themselves are read-only
    assert any("or data read through it" in note for note in ob.notes)


def test_a_writable_callout_key_is_marked_but_still_pairs():
    image = Image()
    t, d = image.text, image.data_section
    wfp_callout(image, d, classify=t + 0x50)
    image.put(image.rdata, guid_bytes("{11111111-2222-3333-4455-66778899AABB}"))
    result = analyze([site("FwpsCalloutRegister3", t, UNK, c(d), c(d + 0x900)),
                      site("FwpsCalloutUnregisterByKey0", t + 0x10, c(image.rdata))],
                     image.memory(writable=lambda a: d <= a < d + 0x1000))
    (reg,) = result.registrations
    assert reg.details["calloutKey"] == f"{{11111111-2222-3333-4455-66778899AABB}} {WRITABLE_TEXT}"
    assert ("guid", "{11111111-2222-3333-4455-66778899AABB}") in reg.identities and reg.status == "paired"
    assert any(n.startswith("calloutKey is read from writable memory") for n in reg.notes)


def test_a_major_function_in_writable_memory_never_names_a_callback():
    image = Image()
    t, d = image.text, image.data_section
    flt_registration(image, d, operations=[(0, 0, t + 0x30, 0)])
    sites = [site("FltRegisterFilter", t, UNK, c(d), c(image.rdata))]
    for writable in (lambda a: True, lambda a: None):
        inventory = analyze(sites, image.memory(writable=writable))
        (plan,) = plan_functions(inventory, lambda address: None)
        assert plan.new_name == f"FltPreOperation_{t + 0x30:X}"
        assert inventory.registrations[0].callbacks[0].detail == f"IRP_MJ_CREATE {WRITABLE_TEXT}"
    inventory = analyze(sites, image.memory(writable=lambda a: False))  # verified read-only: the specific name
    (plan,) = plan_functions(inventory, lambda address: None)
    assert plan.new_name == f"FltPreCreate_{t + 0x30:X}"
