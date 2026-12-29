"""Regression and property tests for the full-sweep findings outside the decoders.

* pairing stays linear in time and memory when thousands of sites share one identity;
* the first pass of ``analyze`` is capped and polled;
* Remove Annotations and a rescan never delete a ``Kernel Callback`` tag added by hand;
* a stored state of another format or version is never replaced;
* a possible callback never creates, renames or types a function in the view;
* one command that cannot be registered never costs the others, and a retry registers it.
"""

from __future__ import annotations

import itertools
import tracemalloc

import binaryninja as bn
import pytest

from builders import Image, c, ld, ob_registration, site
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory import plugin
from kernel_callback_inventory.core import inventory as inventory_module
from kernel_callback_inventory.core import pairing as pairing_module
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.model import CallSite, Registration, Unregistration
from kernel_callback_inventory.core.naming import FunctionPlan
from test_adapter import Driver

# pairing is linear


def _shared(count):
    regs = [site("PsSetLoadImageNotifyRoutine", 0x10 + i, c(0x5000)) for i in range(count)]
    unregs = [site("PsRemoveLoadImageNotifyRoutine", 0x100000 + i, c(0x5000)) for i in range(count)]
    return regs + unregs


def _peak(count):
    sites = _shared(count)
    tracemalloc.start()
    try:
        result = analyze(sites)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


def test_pairing_memory_is_linear_when_every_site_shares_one_identity():
    small, small_peak = _peak(500)
    large, large_peak = _peak(2000)
    for result, count in ((small, 500), (large, 2000)):
        assert all(r.status == "paired" and r.paired_count == count for r in result.registrations)
        assert all(len(r.paired_with) <= pairing_module.MAX_PAIRED_LISTED for r in result.registrations)
        assert all(u.matched for u in result.unregistrations)
    # Four times the sites: a linear pass uses about four times the memory, a quadratic one sixteen times.
    assert large_peak < 8 * small_peak, (small_peak, large_peak)


def test_pairing_answers_are_memoized_and_unions_stop_early():
    count = 3000
    # Every registration has its own key (a unique slot) and two identities each shared with half the sites.
    regs = [Registration(CallSite("KeRegisterBugCheckCallback", i), "bugcheck", "bugcheck",
                         identities=[("const", 0x5000), ("load", 0x6000), ("load", 0x9000 + 8 * i)])
            for i in range(count)]
    unregs = [Unregistration(CallSite("KeDeregisterBugCheckCallback", 0x100000 + i), "bugcheck",
                             ("const", 0x5000) if i % 2 else ("load", 0x6000)) for i in range(count)]
    index = pairing_module._Index(regs, unregs)
    merged = []
    real = pairing_module.heapq.merge

    def counting(*lists, key=None):
        for item in real(*lists, key=key):
            merged.append(1)
            yield item

    pairing_module.heapq.merge = counting
    try:
        for reg in regs:
            pairing_module._pair_one(reg, index)
    finally:
        pairing_module.heapq.merge = real
    assert all(r.status == "paired" and len(r.paired_with) == pairing_module.MAX_PAIRED_LISTED for r in regs)
    assert all(r.paired_count >= count // 2 for r in regs) and "(at least that many)" in regs[0].status_reason
    # Each distinct key merges at most MAX_PAIRED_LISTED items, never the whole shared list.
    assert len(merged) <= count * pairing_module.MAX_PAIRED_LISTED
    assert all(u.matched for u in unregs)
    same = [Registration(CallSite("PsSetLoadImageNotifyRoutine", i), "image", "image", identities=[("const", 1)])
            for i in range(50)]
    index = pairing_module._Index(same, [Unregistration(CallSite("PsRemoveLoadImageNotifyRoutine", 9), "image",
                                                        ("const", 1))])
    for reg in same:
        pairing_module._pair_one(reg, index)
    assert index.computed == 1  # one answer for fifty registrations with the same identity


# the first pass of analyze


def test_the_first_pass_is_polled_and_capped(monkeypatch):
    taken = []

    def endless():
        for index in itertools.count():
            taken.append(index)
            yield site("PsSetLoadImageNotifyRoutine", 0x10 + index, c(0x1000))

    result = analyze(endless(), cancelled=lambda: True)
    assert result.partial and result.registrations == [] and "cancelled" in result.warnings[-1]
    assert len(taken) <= inventory_module._POLL_EVERY + 1
    monkeypatch.setattr(inventory_module, "MAX_INPUT_SITES", 10)
    taken.clear()
    result = analyze(itertools.islice(endless(), 50))
    assert result.partial and any("at least 11 call sites were passed" in w for w in result.warnings)
    assert len(taken) == 11 and len(result.registrations) == 10


# tags added by hand survive


def test_remove_annotations_keeps_a_hand_made_tag_of_the_type():
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    stored = adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
    start, address = stored["tag_sites"][0]
    function = bv.get_function_at(start)
    function.add_tag(adapter.TAG_TYPE, "my own note", address)
    assert len(function.address_tags[address]) == 2
    adapter.remove_annotations(bv)
    assert [tag.data for tag in function.address_tags[address]] == ["my own note"]
    assert all(not tags for at, tags in function.address_tags.items() if at != address)


def test_a_rescan_keeps_a_hand_made_tag_at_an_annotated_site():
    driver = Driver()
    bv = driver.bv
    adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    entry = bv.get_function_at(driver.entry)
    site_address = driver.image.text + 0x20
    entry.add_tag(adapter.TAG_TYPE, "hand note", site_address)
    adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    data = [tag.data for tag in entry.address_tags[site_address]]
    assert data.count("hand note") == 1 and len(data) == 2 and adapter.OWN_TAG.fullmatch(data[1])


def test_unlistable_tags_are_never_removed(monkeypatch):
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
    monkeypatch.setattr(bn.Function, "get_tags_at", lambda self, addr, arch=None, auto=None: 1 / 0)
    problems = []
    _comments, tags, _names = adapter.remove_annotations(bv, problems=problems)
    assert tags == 0 and adapter.stored_state(bv)["tag_sites"]  # kept for a later run
    assert any("could not remove the tag" in p for p in problems)
    assert any(level == "warn" and "listing the tags" in text for level, text, _l in bn.LOG)
    fresh = Driver()
    scan = adapter.scan(fresh.bv)
    adapter.apply_results(fresh.bv, scan, adapter.ApplyOptions())  # annotates; the rescan below replaces its tags
    applied = adapter.apply_results(fresh.bv, scan, adapter.ApplyOptions())
    assert any("could not be listed" in w for w in applied.warnings)


def test_own_tag_pattern_matches_only_the_plugins_text():
    assert adapter.OWN_TAG.fullmatch("ObRegisterCallbacks: registers 2 callbacks; pairing paired")
    assert adapter.OWN_TAG.fullmatch("FltRegisterFilter: registers 1 callback; pairing UNPAIRED".replace("UNPAIRED",
                                                                                                      "unpaired"))
    assert adapter.OWN_TAG.fullmatch("CmRegisterCallbackEx: registers 1 callback; pairing undetermined; 2 unresolved; "
                                     "CmUnRegisterCallback: unregisters (registry); matches a registration")
    for text in ("my own note", "ObRegisterCallbacks: registers callbacks", ""):
        assert not adapter.OWN_TAG.fullmatch(text)


# the stored state of another version


@pytest.mark.parametrize("stored", [{"format": adapter.METADATA_FORMAT, "version": 2,
                                     "names": [[0x140001000, "ProcessNotify_X"]]},
                                    {"format": "something-else"}, "not a dict"])
def test_a_state_of_another_version_is_never_replaced(stored):
    driver = Driver()
    bv = driver.bv
    bv.store_metadata(adapter.METADATA_KEY, stored)
    result = adapter.scan(bv)
    payload = adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
    assert payload["format"] == adapter.METADATA_FORMAT  # returned for display, not stored
    assert bv.query_metadata(adapter.METADATA_KEY) == stored
    assert any(level == "warn" and "does not read" in text for level, text, _l in bn.LOG)
    problems = []
    adapter.remove_annotations(bv, problems=problems)
    assert bv.query_metadata(adapter.METADATA_KEY) == stored
    assert any("could not read the stored state" in p for p in problems)


# possible callbacks change nothing


def test_an_unconfirmed_plan_creates_renames_and_types_nothing():
    driver = Driver()
    bv = driver.bv
    address = driver.image.text + 0x700
    plan = FunctionPlan(address, ["process_notify"], ["ProcessNotify"], new_name=f"ProcessNotify_{address:X}",
                        prototype_role="process_notify", confirmed=False)
    scan = adapter.ScanResult(adapter.scan(bv).inventory, [plan])
    before = list(bv.mutations)
    applied = adapter.apply_results(bv, scan, adapter.ApplyOptions(annotate=False))
    assert applied.created == applied.renamed == applied.typed == 0 and bv.mutations == before
    assert bv.get_function_at(address) is None


def test_possible_callbacks_from_a_scan_are_left_alone():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0), (0, 1, t + 0x20, 0)])
    image.stores.append((r + 2, 2, c(1)))
    from kernel_callback_inventory.core.naming import plan_functions

    plans = {p.address: p for p in plan_functions(analyze([site("ObRegisterCallbacks", t, c(r), c(0x5000))],
                                                          image.memory()), lambda a: None)}
    assert plans[t + 0x10].confirmed and plans[t + 0x10].new_name
    assert not plans[t + 0x20].confirmed and plans[t + 0x20].new_name is None


# command registration


def test_one_failing_command_registration_costs_only_that_command(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    real = bn.PluginCommand.register
    calls = []

    def flaky(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 2:
            raise RuntimeError("injected registration failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(bn.PluginCommand, "register", staticmethod(flaky))
    plugin.register()
    names = [c["name"] for c in bn.PluginCommand.registered]
    assert len(names) == len(plugin.COMMANDS) - 1 and not plugin._REGISTERED
    assert any(level == "warn" and "could not be registered" in text for level, text, _l in bn.LOG)
    plugin.register()  # the retry registers only the missing command
    names = [c["name"] for c in bn.PluginCommand.registered]
    assert len(names) == len(set(names)) == len(plugin.COMMANDS) and plugin._REGISTERED
    assert not plugin._COMMANDS_DONE


def test_load_pairs_are_still_compared_by_kind():
    """A loaded routine never pairs with a constant one (the alternatives logic leaves identity kinds alone)."""
    result = analyze([site("PsSetLoadImageNotifyRoutine", 0x10, c(0x5000)),
                      site("PsRemoveLoadImageNotifyRoutine", 0x20, ld(0x5000))])
    assert result.registrations[0].status == "undetermined"


# every core access raises in turn


def _everything():
    from test_invariant_provenance import _texts_image

    image, sites, _pieces = _texts_image()
    from builders import flt_registration

    flt_registration(image, image.rdata + 0x1000, operations=[(0, 0, image.text + 0x30, 0)],
                     contexts=[(1, 0, image.text + 0x40, 0x10, b"Tag1", 0, 0)])
    image.stores += [(image.rdata + 0x1000 + 0x100 + 32, 1, c(3)), (image.rdata + 0x402, 2, c(1))]
    sites.append(site("FltRegisterFilter", image.text + 9, c(0), c(image.rdata + 0x1000), c(image.data_section)))
    return image, sites


@pytest.mark.parametrize("callback", ["read", "stores", "writable"])
def test_every_core_access_may_fail_in_turn(callback):
    """Fault injection: the Nth call of each caller-supplied callback raises; the analysis always completes, the
    failure is a reported problem, and the elements not touched by it are still analysed."""
    image, sites = _everything()
    calls = []

    def callbacks(fail_at):
        def read(address, length):
            calls.append(1)
            if callback == "read" and len(calls) == fail_at:
                raise RuntimeError("injected read failure")
            return image.read(address, length)

        def stores(address, length):
            calls.append(1)
            if callback == "stores" and len(calls) == fail_at:
                raise RuntimeError("injected stores failure")
            return [s for s in image.stores if address <= s[0] < address + length]

        def writable(address):
            calls.append(1)
            if callback == "writable" and len(calls) == fail_at:
                raise RuntimeError("injected writability failure")
            return False

        from kernel_callback_inventory.core.memory import Memory

        return Memory(read, stores=stores, writable=writable)

    clean = analyze(sites, callbacks(0))
    total = len(calls)
    assert total > 20 and clean.registrations
    for fail_at in range(1, total + 1):
        calls.clear()
        result = analyze(sites, callbacks(fail_at))  # never raises
        assert len(result.registrations) == len(clean.registrations), fail_at
        if len(calls) >= fail_at:
            assert result.partial or result.warnings != clean.warnings or \
                any(r.notes != c.notes or r.details != c.details
                    for r, c in zip(result.registrations, clean.registrations)), fail_at
