"""Every run-time store loss that :class:`Memory` records reaches the report, against the site that caused it.

Fault-injection property over every image-reading path of the analysis (structure
decoders, the Altitude, the bug-check component, the power-setting GUID, the
callback object name and its guess, the calloutKey of an unregistration): with a
stores callback that raises or returns an over-wide store, each loss is a warning
naming the right call site, the inventory is partial, and a string read while stores
were lost is marked instead of being shown as a fact.
"""

from __future__ import annotations

import pytest

from builders import UNK, Image, c, flt_registration, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory.core import inventory as inventory_module
from kernel_callback_inventory.core.inventory import UNCERTAIN_TEXT, analyze
from kernel_callback_inventory.core.memory import MAX_STORE_WIDTH, Memory


def _altitude(image):
    alt = image.rdata + 0x200
    image.unicode_string(alt, "385200", image.rdata + 0x280)
    return alt, [site("CmRegisterCallbackEx", 0x140001100, c(image.text + 0x20), c(alt), UNK, UNK, c(0x140005000))]


def _callback_object(image):
    attributes = image.rdata + 0x400
    image.u32(attributes, 48)
    image.ptr(attributes + 16, image.rdata + 0x480)
    image.unicode_string(image.rdata + 0x480, "\\Callback\\PowerState", image.rdata + 0x500)
    return attributes, [site("ExCreateCallback", 0x140001100, c(0x140005010), c(attributes), c(0), c(1))]


def _ob(image):
    reg = image.data_section
    ob_registration(image, reg, operations=[(0, 1, image.text + 0x10, 0)])
    return reg, [site("ObRegisterCallbacks", 0x140001100, c(reg), c(reg + 0x900))]


def _flt(image):
    reg = image.rdata
    flt_registration(image, reg, callbacks={"flt_unload": image.text + 0x20}, operations=[(0, 0, image.text, 0)])
    return reg, [site("FltRegisterFilter", 0x140001100, UNK, c(reg), c(image.data_section))]


def _wfp(image):
    callout = image.rdata + 0x700
    wfp_callout(image, callout, classify=image.text + 0x50)
    return callout, [site("FwpsCalloutRegister0", 0x140001100, UNK, c(callout), c(image.data_section))]


PATHS = [_altitude, _callback_object, _ob, _flt, _wfp]
FOLLOWER = site("PsSetLoadImageNotifyRoutine", 0x140001200, c(0x140001900))


def _raising(address, length):
    raise RuntimeError("stores unavailable")


def _wide(target):
    def stores(address, length):
        return [(target, 2 * MAX_STORE_WIDTH, c(0))] if address <= target < address + length else []
    return stores


@pytest.mark.parametrize("build", PATHS)
@pytest.mark.parametrize("fault", ["raising", "wide"])
def test_every_store_loss_is_a_warning_of_its_own_site(build, fault):
    image = Image()
    target, sites = build(image)
    memory = Memory(image.read, stores=_raising if fault == "raising" else _wide(target))
    result = analyze(sites + [FOLLOWER], memory)
    assert memory.losses, "the fault must cause at least one loss"
    own = f"{sites[0].api} at {sites[0].address:#x}: "
    for loss in memory.losses:
        assert own + loss in result.warnings  # reported, once, against the site whose read lost it
    assert not any(w.startswith("PsSetLoadImageNotifyRoutine at") for w in result.warnings)
    assert result.partial


def test_the_altitude_read_while_stores_were_lost_is_not_a_fact():
    """The reviewed repro: a 128-byte store over the Altitude string."""
    image = Image()
    alt, sites = _altitude(image)
    image.stores.append((alt, 128, c(0)))
    callout = image.rdata + 0x700
    wfp_callout(image, callout, classify=image.text + 0x50)
    sites.append(site("FwpsCalloutRegister0", 0x140001200, UNK, c(callout), c(image.data_section)))
    memory = image.memory()
    result = analyze(sites, memory)
    assert len(memory.losses) == 1 and result.partial
    assert result.warnings == [f"CmRegisterCallbackEx at 0x140001100: {memory.losses[0]}"]
    cm = result.registrations[0]
    assert cm.details["Altitude"] == f"385200 {UNCERTAIN_TEXT}"
    assert any("Altitude: the run-time stores into it could not all be read" in n for n in cm.notes)


def test_the_callback_object_name_read_while_stores_were_lost_is_not_a_fact():
    image = Image()
    _attributes, sites = _callback_object(image)
    sites.append(site("ExRegisterCallback", 0x140001200, ld(0x140005010), c(image.text + 0x30), c(0)))
    memory = Memory(image.read, stores=_raising)
    result = analyze(sites, memory)
    assert len(memory.losses) == 2 and result.partial
    assert all(w.startswith("ExCreateCallback at 0x140001100: ") for w in result.warnings)
    (record,) = result.callback_objects
    assert record["name"] == f"\\Callback\\PowerState {UNCERTAIN_TEXT}" and not record["guessed"]
    assert result.registrations[0].details["CallbackObject"] == record["name"]


def test_clean_reads_are_unmarked():
    image = Image()
    _alt, sites = _altitude(image)
    result = analyze(sites, image.memory())
    assert result.registrations[0].details["Altitude"] == "385200" and not result.partial and not result.warnings


def test_a_loss_recorded_outside_the_reads_is_still_reported(monkeypatch):
    """The safety net: a loss no wrapped read claimed is flushed at the end, never charged to a site."""
    image = Image()
    memory = image.memory()
    memory.losses.append("a stray loss")
    result = analyze([FOLLOWER], memory)
    assert result.warnings == ["a stray loss"] and result.partial

    real = inventory_module._Analysis.register

    def lossy(self, site_, spec, objects):
        real(self, site_, spec, objects)
        memory.losses.append("lost outside a read")

    monkeypatch.setattr(inventory_module._Analysis, "register", lossy)
    fresh = image.memory()
    memory = fresh
    result = analyze([FOLLOWER, site("PsSetLoadImageNotifyRoutine", 0x140001300, c(0x140001A00))], fresh)
    assert result.warnings.count("lost outside a read") == 2 and result.partial
