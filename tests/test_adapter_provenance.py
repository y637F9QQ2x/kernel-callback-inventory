"""Fact provenance through the adapter: writable segments, the result slot's dominance, run-time names."""

from __future__ import annotations

import binaryninja as bn

from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core.inventory import MEMORY_KEY, WRITABLE_SOURCE
from test_adapter import Driver

MLIL = bn.MLIL


def _writable_data(driver):
    """Split the Driver's data segment: .rdata stays read-only, .data (the OB registration) becomes writable."""
    image = driver.image
    bv = driver.bv
    bv._segments = [bn.Segment(image.text, 0x2000),
                    bn.Segment(image.rdata, 0x2000, bn.SegmentFlag.SegmentReadable),
                    bn.Segment(image.data_section, 0x3000,
                               bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable)]
    return bv


def test_structures_state_their_segment_and_writable_callbacks_are_marked():
    driver = Driver()
    inventory = adapter.scan(_writable_data(driver)).inventory
    (ob,) = [r for r in inventory.registrations if r.site.api == "ObRegisterCallbacks"]
    (flt,) = [r for r in inventory.registrations if r.site.api == "FltRegisterFilter"]
    assert ob.details[MEMORY_KEY].startswith("writable") and flt.details[MEMORY_KEY] == "read-only"
    assert [cb.source for cb in ob.callbacks] == [WRITABLE_SOURCE]
    assert all(cb.source == "static" for cb in flt.callbacks)
    assert any("is in writable memory" in note for note in ob.notes)
    stored = adapter.store_state(driver.bv, "T", adapter.scan(driver.bv), None)
    assert f"({WRITABLE_SOURCE})" in stored["markdown"] and "ImageMemory: read-only" in stored["plaintext"]


def test_a_view_without_segments_says_the_memory_is_not_known():
    driver = Driver()
    driver.bv._segments = []
    inventory = adapter.scan(driver.bv).inventory
    for reg in inventory.registrations:
        if MEMORY_KEY in reg.details:
            assert reg.details[MEMORY_KEY].startswith("not known")
            assert all(cb.source != "static" for cb in reg.callbacks if cb.role.startswith(("ob_", "flt_")))


def test_a_failing_segment_read_is_reported_and_unknown(monkeypatch):
    driver = Driver()
    monkeypatch.setattr(bn.Segment, "writable", property(lambda self: 1 / 0))
    inventory = adapter.scan(driver.bv).inventory
    assert inventory.partial
    assert any("reading whether a segment is writable failed" in w for w in inventory.warnings)
    (ob,) = [r for r in inventory.registrations if r.site.api == "ObRegisterCallbacks"]
    assert ob.details[MEMORY_KEY].startswith("not known")


def test_the_result_slot_is_only_a_store_in_the_calls_own_block():
    """A store of the returned handle after a branch is not a fact about every return of the call."""
    driver = Driver()
    entry = driver.bv.get_function_at(driver.entry)
    sites = {(s.api, s.address): s for s in adapter.collect_sites(driver.bv).sites}
    t = driver.image.text
    assert sites[("ExRegisterCallback", t + 0x50)].result_slot == driver.cb_handle
    call_index = next(i for i, ins in enumerate(entry.mlil.instructions) if ins.address == t + 0x50)
    entry.mlil.split_blocks(call_index + 1)  # the store is in the next block: another path may skip it
    sites = {(s.api, s.address): s for s in adapter.collect_sites(driver.bv).sites}
    assert sites[("ExRegisterCallback", t + 0x50)].result_slot is None
    inventory = adapter.scan(driver.bv).inventory
    (ex,) = [r for r in inventory.registrations if r.site.api == "ExRegisterCallback"]
    assert "handle slot" not in ex.details
    assert any("not stored to a global right after the call" in n for n in ex.notes)


def test_a_redefined_result_is_not_a_slot():
    view = bn.BinaryView(b"\x00" * 0x100)
    fake = view.add_fake_function(0x10)
    handle, other = bn.Variable("handle"), bn.Variable("other")
    fake.set_mlil([
        bn.call(0x10, 0x99, output=[handle]),
        MLIL("MLIL_SET_VAR", 0x14, dest=handle, src=bn.const(0)),
        MLIL("MLIL_STORE", 0x18, dest=bn.const(0x5000), src=MLIL("MLIL_VAR", src=handle), size=8),
        MLIL("MLIL_STORE", 0x1C, dest=bn.const(0x6000), src=MLIL("MLIL_VAR", src=other), size=8),
    ])
    assert adapter._result_slot(fake.mlil[0]) is None
    fake.set_mlil([bn.call(0x10, 0x99, output=[handle]),
                   MLIL("MLIL_STORE", 0x18, dest=bn.const(0x5000), src=MLIL("MLIL_VAR", src=handle), size=8)])
    assert adapter._result_slot(fake.mlil[0]) == 0x5000


def test_an_unreadable_basic_block_gives_no_slot(monkeypatch):
    driver = Driver()
    monkeypatch.setattr(bn.MLIL, "il_basic_block", property(lambda self: None))
    sites = adapter.collect_sites(driver.bv).sites
    assert all(s.result_slot is None for s in sites)
