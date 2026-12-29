"""Regression and property tests for the second full-sweep findings.

* ``FLT_REGISTRATION.Version`` decides which callback fields exist, so a run-time value other than the image's is
  followed both ways (the fields of only one layout are conditional), never chosen alone;
* an ``OB_OPERATION_REGISTRATION.ObjectType`` set at run time over another object type in the image names the image
  type in a note, offers it as the alternative and marks the callbacks it labels;
* the report and the JSON export say "renamed" / "typed" only for edits the view received;
* a tag is never added without the record Remove Annotations needs, and an unreadable comment never doubles a tag;
* an indirect jump to a registration API inside a larger function is never dropped without a warning;
* the global property: a run-time store into any byte never creates or relabels a plain fact, and never removes an
  image callback without a word.
"""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from builders import UNK, Image, c, flt_registration, ld, ob_registration, site
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core.flt_decode import FLT_CALLBACK_FIELDS, decode_flt_registration
from kernel_callback_inventory.core.inventory import RUNTIME_KEY, RUNTIME_TEXT, analyze
from kernel_callback_inventory.core.memory import Memory
from kernel_callback_inventory.core.model import is_fact
from kernel_callback_inventory.core.naming import NOT_RENAMED_NOTE, PLANNED_NOTE, plan_functions, shown_name
from kernel_callback_inventory.core.report import markdown_report, to_json
from test_adapter import MLIL, Driver, call, const, load

# FLT Version followed both ways


def _flt_all_callbacks(image, version):
    t = image.text
    callbacks = {role: t + 0x10 * (index + 1) for index, (role, *_rest) in enumerate(FLT_CALLBACK_FIELDS)}
    flt_registration(image, image.rdata, version=version, callbacks=callbacks, terminate=False, ops_address=0)
    return callbacks


def _flt(image, stores=()):
    image.stores += list(stores)
    result = analyze([site("FltRegisterFilter", image.text, UNK, c(image.rdata), c(image.data_section))],
                     image.memory(writable=lambda a: False))
    (reg,) = result.registrations
    return result, reg


def test_a_run_time_version_older_than_the_image_keeps_the_newer_callbacks_as_possible():
    """The blocker repro: image 0x0203, a run-time store of 0x0200; SectionNotification is never dropped."""
    image = Image()
    t = image.text
    image_only = {"flt_section_notification": t + 0x10, "flt_unload": t + 0x20}
    flt_registration(image, image.rdata, version=0x0203, callbacks=image_only, terminate=False, ops_address=0)
    result, reg = _flt(image, [(image.rdata + 2, 2, c(0x0200))])
    found = {cb.role: cb for cb in reg.callbacks}
    assert set(found) == {"flt_section_notification", "flt_unload"}
    assert is_fact(found["flt_unload"])  # in every layout: a plain fact
    section = found["flt_section_notification"]
    assert section.address == t + 0x10 and not is_fact(section)
    assert "SectionNotificationCallback exists only in FLT_REGISTRATION version 0x0202" in section.uncertain
    assert any("Version is set to 0x200 at run time and holds 0x203 in the image" in u for u in reg.unresolved)
    assert any("holds 0x203 in the image" in w for w in result.warnings)
    assert any(n.startswith("Version 0x0200 is set at run time (the image holds 0x0203)") for n in reg.notes)
    assert reg.details["Version"] == "0x0200" and "Version" in reg.details[RUNTIME_KEY]
    (plan_unload, plan_section) = sorted(plan_functions(result, lambda a: None), key=lambda p: p.address != t + 0x20)
    assert plan_unload.confirmed and not plan_section.confirmed  # a possible callback names nothing


def test_a_run_time_version_newer_than_the_image_decodes_the_extra_fields_only_as_possible():
    """The reverse: image 0x0200, a run-time 0x0203; bytes past the image structure are never plain facts."""
    image = Image()
    t = image.text
    flt_registration(image, image.rdata, version=0x0200, callbacks={"flt_unload": t + 0x20}, terminate=False,
                     ops_address=0)
    image.ptr(image.rdata + 104, t + 0x30)  # past sizeof(FLT_REGISTRATION) of 0x0200 (88 bytes)
    _result, reg = _flt(image, [(image.rdata + 2, 2, c(0x0203))])
    found = {cb.role: cb for cb in reg.callbacks}
    assert is_fact(found["flt_unload"])
    assert found["flt_section_notification"].address == t + 0x30 and not is_fact(found["flt_section_notification"])


def test_every_version_pair_lists_every_field_of_either_layout():
    """Property over every pair of known versions: a field of either layout is listed, and it is a plain fact
    exactly when both layouts have it."""
    for image_version in (0x0200, 0x0201, 0x0202, 0x0203):
        for stored in (0x0200, 0x0201, 0x0202, 0x0203):
            image = Image()
            callbacks = _flt_all_callbacks(image, image_version)
            _result, reg = _flt(image, [(image.rdata + 2, 2, c(stored))])
            found = {cb.role: cb for cb in reg.callbacks}
            for role, _name, _a, _b, since in FLT_CALLBACK_FIELDS:
                in_image, in_stored = image_version >= since, stored >= since
                if in_image or in_stored:
                    assert role in found and found[role].address == callbacks[role], (image_version, stored, role)
                    assert is_fact(found[role]) == (in_image and in_stored), (image_version, stored, role)


def test_an_unresolved_or_invalid_image_version():
    image = Image()
    _flt_all_callbacks(image, 0x0203)
    _result, reg = _flt(image, [(image.rdata + 2, 2, UNK)])
    found = {cb.role: cb for cb in reg.callbacks}
    assert is_fact(found["flt_unload"]) and not is_fact(found["flt_section_notification"])
    assert any("(the image holds 0x0203)" in n and "conditional" in n for n in reg.notes)
    image = Image()
    _flt_all_callbacks(image, 0x0203)
    image.u16(image.rdata + 2, 0)  # the image Version is no FLT version: only the run-time one is followed
    image.stores.append((image.rdata + 2, 2, c(0x0203)))
    decoded = decode_flt_registration(image.memory(), image.rdata)
    assert decoded.version == 0x0203 and not decoded.callback_conditions and not decoded.uncertain
    assert any("holds 0x0000 in the image, which is not an FLT_REGISTRATION version" in n for n in decoded.notes)
    image.stores[-1] = (image.rdata + 2, 2, c(0x0210))  # an unknown 2.x version: the latest layout, noted
    decoded = decode_flt_registration(image.memory(), image.rdata)
    assert any("unknown FLT_REGISTRATION version 0x0210" in n for n in decoded.notes)


# OB ObjectType set at run time


def _ob_case(stored):
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(r + 0xF00, 1, t + 0x10, 0)])
    image.stores.append((r + 0x100, 8, stored(r)))
    names = {r + 0xF00: "__imp_PsProcessType", r + 0xF08: "__imp_PsThreadType"}.get
    result = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))],
                     image.memory(writable=lambda a: False), names)
    (reg,) = result.registrations
    return result, reg


@pytest.mark.parametrize("stored", [lambda r: ld(r + 0xF08), lambda r: c(r + 0xF08)], ids=["load", "const"])
def test_a_run_time_object_type_over_another_image_type_is_never_a_plain_label(stored):
    """The major repro: the image holds PsProcessType, code stores PsThreadType."""
    result, reg = _ob_case(stored)
    (entry,) = reg.details["Operations"]
    assert entry["ObjectType"] == "PsThreadType" and entry["ObjectTypeInImage"] == "PsProcessType"
    assert entry[RUNTIME_KEY] == ["ObjectType"]
    (pre,) = reg.callbacks
    assert pre.detail == f"PsThreadType {RUNTIME_TEXT}: OB_OPERATION_HANDLE_CREATE"
    assert any("set at run time to PsThreadType and holds PsProcessType in the image" in n for n in reg.notes)
    assert any("PsProcessType" in u for u in reg.unresolved) and any("PsProcessType" in w for w in result.warnings)


def test_a_run_time_object_type_over_the_same_or_null_image_type():
    result, reg = _ob_case(lambda r: ld(r + 0xF00))  # the same type: nothing to offer, the note says so
    assert reg.callbacks[0].detail == "PsProcessType: OB_OPERATION_HANDLE_CREATE"
    assert "ObjectTypeInImage" not in reg.details["Operations"][0] and not reg.unresolved
    assert any("the object type the image holds too" in n for n in reg.notes)
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0)])
    image.stores.append((r + 0x100, 8, UNK))
    (reg,) = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory()).registrations
    assert any("set at run time to a value that is not resolved (the image holds NULL)" in n for n in reg.notes)


def test_an_object_type_in_writable_memory_does_not_label_a_callback_as_a_fact():
    image = Image()
    t, d = image.text, image.data_section
    ob_registration(image, d, operations=[(d + 0xF00, 1, t + 0x10, 0)])
    sites = [site("ObRegisterCallbacks", t, c(d), c(image.rdata))]
    names = {d + 0xF00: "__imp_PsProcessType"}.get
    (reg,) = analyze(sites, image.memory(writable=lambda a: True), names).registrations
    assert reg.callbacks[0].detail.startswith("PsProcessType (image value; writable memory")
    (reg,) = analyze(sites, image.memory(writable=lambda a: False), names).registrations
    assert reg.callbacks[0].detail == "PsProcessType: OB_OPERATION_HANDLE_CREATE"


# the global fact property

#: Constants that are also valid values of the control and label fields (versions, an address with a symbol).
_FACT_SWEEP = (0x0200, 0x0203, 0x140003F08)


#: Words that mark a callback's label as not a plain image fact.
_LABEL_MARKS = ("run time", "unresolved", "writable")


def _facts(registration):
    """The plain facts: a callback that is a fact itself AND whose label (major function, object type) is unmarked."""
    return {(cb.role, cb.address, cb.detail) for cb in registration.callbacks
            if is_fact(cb) and not any(mark in cb.detail for mark in _LABEL_MARKS)}


def _builders():
    def flt(image):
        _flt_all_callbacks(image, 0x0203)
        flt_registration(image, image.rdata + 0x400, version=0x0203,
                         callbacks={"flt_unload": image.text + 0x200}, operations=[(3, 0, image.text + 0x210, 0)])
        regions = [(image.rdata, 112), (image.rdata + 0x400, 112), (image.rdata + 0x500, 34)]
        return regions, [site("FltRegisterFilter", image.text, UNK, c(image.rdata), c(image.data_section)),
                         site("FltRegisterFilter", image.text + 8, UNK, c(image.rdata + 0x400),
                              c(image.data_section + 8))]

    def ob(image):
        r = image.rdata
        ob_registration(image, r, operations=[(0x140003F00, 1, image.text + 0x10, image.text + 0x18)])
        return [(r, 40), (r + 0x100, 32)], [site("ObRegisterCallbacks", image.text, c(r), c(image.data_section))]

    return {"flt": flt, "ob": ob}


@pytest.mark.parametrize("name", ["flt", "ob"])
def test_a_store_never_creates_or_relabels_a_plain_fact_and_never_drops_an_image_callback(name):
    """Property, over every aligned field of every decoded structure and constants that are valid values of the
    fields that decide or label the callbacks: after a run-time store, every plain fact was a plain fact before
    (same role, address and label), and every image callback is still listed or the loss is reported."""
    build = _builders()[name]
    names = {0x140003F00: "__imp_PsProcessType", 0x140003F08: "__imp_PsThreadType"}.get

    def run(stores):
        image = Image()
        regions, sites = build(image)
        image.stores += stores
        memory = Memory(image.read, stores=lambda a, n: [s for s in image.stores if a <= s[0] < a + n],
                        writable=lambda a: False)
        return analyze(sites, memory, names), regions

    baseline, regions = run([])
    before = [_facts(reg) for reg in baseline.registrations]
    listed = [{(cb.role, cb.address) for cb in reg.callbacks} for reg in baseline.registrations]
    checked = 0
    for start, length in regions:
        for width in (1, 2, 4, 8):
            for offset in range(0, length - width + 1, width):
                for value in _FACT_SWEEP:
                    result, _regions = run([(start + offset, width, c(value))])
                    checked += 1
                    for index, reg in enumerate(result.registrations):
                        new_facts = _facts(reg) - before[index]
                        assert not new_facts, (name, hex(start + offset), width, hex(value), new_facts)
                        missing = listed[index] - {(cb.role, cb.address) for cb in reg.callbacks}
                        if missing:
                            assert result.partial or reg.unresolved, (name, hex(start + offset), width, missing)
    assert checked > 100


# the report states only edits that happened


def _json(bv):
    return json.loads(adapter.stored_state(bv)["json"])


def _symbol(bv, address):
    found = bv.get_symbol_at(address)
    return None if found is None else found.name


def _assert_truthful(bv, data):
    """Every function the JSON says was renamed carries that name in the view; every other shown name is the
    view's current name (or the planned name of a plan never applied, which says so)."""
    for function in data["functions"]:
        current = _symbol(bv, function["address"])
        if function["renamed"]:
            assert current == function["name"] == function["planned_name"], function
        elif function["applied"] and function["planned_name"]:
            assert function["name"] != function["planned_name"] or current == function["name"], function
            assert any("was not applied" in n for n in function["notes"]), function


@pytest.mark.parametrize("options", [adapter.ApplyOptions(rename=False), adapter.ApplyOptions(create_functions=False),
                                     adapter.ApplyOptions(rename=False, prototypes=False, annotate=False),
                                     adapter.ApplyOptions()], ids=["no-rename", "no-create", "nothing", "all"])
def test_the_report_names_only_what_the_view_received(options):
    """The major repro: rename off reported renamed=true for every callback."""
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    applied = adapter.apply_results(bv, result, options)
    adapter.store_state(bv, "T", result, applied)
    data = _json(bv)
    assert sum(f["renamed"] for f in data["functions"]) == applied.renamed
    assert sum(f["typed"] for f in data["functions"]) == applied.typed
    assert all(f["applied"] for f in data["functions"])
    _assert_truthful(bv, data)
    if not options.rename:
        unload = next(f for f in data["functions"] if f["address"] == driver.unload)
        assert unload["planned_name"] == f"FilterUnload_{driver.unload:X}" and unload["renamed"] is False
        assert unload["name"] != unload["planned_name"] and bv.get_symbol_at(driver.unload) is None
        text = adapter.stored_state(bv)["markdown"]
        assert NOT_RENAMED_NOTE.format(name=unload["planned_name"]) in text


def test_a_failed_or_cancelled_rename_is_never_reported_as_made(monkeypatch):
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    original = bn.BinaryView.define_user_symbol

    def flaky(self, symbol):
        if symbol.address == driver.pre:
            raise RuntimeError("injected rename failure")
        return original(self, symbol)

    monkeypatch.setattr(bn.BinaryView, "define_user_symbol", flaky)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    adapter.store_state(bv, "T", result, applied)
    data = _json(bv)
    pre = next(f for f in data["functions"] if f["address"] == driver.pre)
    assert pre["renamed"] is False and pre["name"] != pre["planned_name"]
    assert sum(f["renamed"] for f in data["functions"]) == applied.renamed > 0
    _assert_truthful(bv, data)
    monkeypatch.setattr(bn.BinaryView, "define_user_symbol", original)
    fresh = Driver()
    scanned = adapter.scan(fresh.bv)
    cancelled = adapter.apply_results(fresh.bv, scanned, adapter.ApplyOptions(), cancelled=lambda: True)
    assert cancelled.cancelled and cancelled.renamed == 0
    adapter.store_state(fresh.bv, "T", scanned, cancelled)
    data = _json(fresh.bv)
    assert data["functions"] and not any(f["renamed"] for f in data["functions"])
    _assert_truthful(fresh.bv, data)


def test_a_plan_that_was_never_applied_is_shown_as_planned():
    driver = Driver()
    result = adapter.scan(driver.bv)
    data = to_json(result.inventory, result.plans)
    named = [f for f in data["functions"] if f["planned_name"]]
    assert named and all(not f["renamed"] and not f["applied"] and PLANNED_NOTE in f["notes"] for f in named)
    assert PLANNED_NOTE in markdown_report(result.inventory, "T", result.plans)
    plan = result.plans[0]
    for renamed, expected in ((True, plan.new_name), (False, plan.current_name), (None, plan.new_name)):
        plan.renamed = renamed
        assert shown_name(plan)[0] == expected


# tags: no orphan, no duplicate


def _own_tags(bv):
    return [(start, address) for start, function in bv._functions.items()
            for address, tags in function.address_tags.items() for tag in tags if adapter._is_own_tag(tag)]


@pytest.mark.parametrize("start", [property(lambda self: 1 / 0), property(lambda self: None)], ids=["raises", "none"])
def test_a_tag_is_never_added_without_the_record_that_removes_it(monkeypatch, start):
    """The minor repro: a function start that raises (or is no int) after add_tag left an unremovable tag."""
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    with monkeypatch.context() as patch:
        patch.setattr(bn.Function, "start", start)
        applied = adapter.apply_results(bv, result, adapter.ApplyOptions(create_functions=False, rename=False,
                                                                         prototypes=False))
    assert applied.tags == 0 and not applied.tag_sites and not _own_tags(bv)
    assert any(w.startswith("could not tag") for w in applied.warnings)
    adapter.store_state(bv, "T", result, applied)
    adapter.remove_annotations(bv)
    assert not _own_tags(bv) and not adapter.stored_state(bv)["tag_sites"]


def test_an_unreadable_comment_never_doubles_the_plugins_tag(monkeypatch):
    driver = Driver()
    bv = driver.bv
    adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    first = sorted(_own_tags(bv))
    assert first
    monkeypatch.setattr(bn.Function, "get_comment_at", lambda self, addr: 1 / 0)
    applied = adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    assert sorted(_own_tags(bv)) == first  # replaced, never doubled
    assert any(w.startswith("could not comment") for w in applied.warnings)


# an indirect jump is never silently dropped


def test_an_indirect_jump_inside_a_larger_function_is_a_warning():
    image = Image()
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat, "PsSetLoadImageNotifyRoutine"))
    big = bv.add_fake_function(t + 0x200, 0x100)
    big.set_mlil([MLIL("MLIL_SET_VAR", t + 0x200, dest=bn.Variable("a"), src=const(1)),
                  MLIL("MLIL_SET_VAR", t + 0x204, dest=bn.Variable("b"), src=const(2)),
                  call(t + 0x210, iat, const(t + 0x600)),
                  MLIL("MLIL_JUMP", t + 0x220, dest=load(iat))])
    bn.LOG.clear()
    collected = adapter.collect_sites(bv)
    assert [s.address for s in collected.sites] == [t + 0x210] and collected.partial
    assert any("at least 1 indirect jumps" in w and f"PsSetLoadImageNotifyRoutine at {t + 0x220:#x}" in w
               for w in collected.warnings)
    assert any(level == "warn" and "indirect jumps" in text for level, text, _l in bn.LOG)
    scan = adapter.scan(bv)
    assert scan.inventory.partial and any("indirect jumps" in w for w in scan.inventory.warnings)
