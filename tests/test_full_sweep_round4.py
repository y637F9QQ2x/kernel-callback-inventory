"""Full-sweep round 4: each finding as a regression test, plus the invariants that keep its class from recurring.

* Fact provenance: a callout key decoded while the run-time stores into it could not all be read is uncertain on
  BOTH sides of a pair (one helper, ``_key_identity``), so it never makes a registration paired or UNPAIRED; every
  value of a structure decoded while stores were lost is marked (``RunTimeStores``, possible callbacks, marked labels
  and texts); every decoded field whose run-time value is not resolved is shown as unresolved AND listed under the
  registration's unresolved items (one renderer, ``_show``); a known object type is never dropped for lack of a name.
* Graceful degradation: a record that is not a CallSite and a registration whose pairing fails are skipped with a
  warning; the rest of the analysis completes.
* Warning sink: the apply and annotate cancel messages go through ``Problems.note`` (logged at warn at once).
"""

from __future__ import annotations

import itertools

import binaryninja as bn
import pytest

from builders import UNK, Image, c, flt_registration, guid_bytes, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core import inventory as inventory_module
from kernel_callback_inventory.core import pairing as pairing_module
from kernel_callback_inventory.core.inventory import (RUNTIME_KEY, STORES_KEY, UNCERTAIN_TEXT, UNRESOLVED,
                                                      UNRESOLVED_RUNTIME, WRITABLE_TEXT, analyze)
from kernel_callback_inventory.core.memory import Memory, StoreLoss
from kernel_callback_inventory.core.model import CallSite, is_confirmed, is_fact
from test_adapter import Driver

KEY = "{11111111-2222-3333-4455-66778899AABB}"
OTHER = "{99999999-8888-7777-6655-443322110000}"


# the registration-side callout key


def _wfp(reg_lost: bool, unreg_lost: bool, unreg_key: str = OTHER, with_unreg: bool = True, by_id: bool = False):
    """A callout and an unregistration key, both in writable .data; either side may lose its stores."""
    image = Image()
    t, d = image.text, image.data_section
    callout, key_at = d + 0x100, d + 0x400
    wfp_callout(image, callout, key=KEY, classify=t + 0x50)
    image.put(key_at, guid_bytes(unreg_key))

    def stores(address, length):
        lost = (reg_lost and address <= callout < address + length) or \
               (unreg_lost and address <= key_at < address + length)
        return [StoreLoss("more than 1024 code references to the structure")] if lost else []

    memory = Memory(image.read, stores=stores, writable=lambda a: a >= d)
    sites = [site("FwpsCalloutRegister3", t, UNK, c(callout), c(d + 0x800))]
    if with_unreg:
        sites.append(site("FwpsCalloutUnregisterByKey0", t + 0x10, c(key_at)))
    if by_id:
        sites.append(site("FwpsCalloutUnregisterById0", t + 0x20, ld(d + 0x800)))
    return analyze(sites, memory)


def test_a_registration_key_read_while_stores_were_lost_never_makes_it_unpaired():
    """The reviewed repro: the lost-store key was a certain ('guid', key) identity, so the registration was UNPAIRED
    with 'every unregistration found in its group undoes something else'."""
    result = _wfp(reg_lost=True, unreg_lost=False)
    (reg,) = result.registrations
    assert reg.details["calloutKey"] == f"{KEY} {UNCERTAIN_TEXT}"
    assert ("guid", KEY) in reg.identities and ("guid", KEY) in reg.uncertain_identities  # bare, never marked
    assert reg.status == "undetermined" and "undoes something else" not in reg.status_reason
    assert "FwpsCalloutUnregisterByKey0 at" in reg.status_reason and "could not all be read" in reg.status_reason
    assert reg.details[STORES_KEY] and result.partial


def test_a_registration_key_read_while_stores_were_lost_never_makes_it_paired():
    result = _wfp(reg_lost=True, unreg_lost=False, unreg_key=KEY)
    (reg,) = result.registrations
    assert reg.status == "undetermined" and reg.paired_with == [] and reg.paired_count == 0
    assert "may differ at run time" in reg.status_reason


def test_another_identity_still_decides_a_registration_with_an_uncertain_key():
    """The callout id global is a certain identity: an unregistration by id pairs the registration."""
    result = _wfp(reg_lost=True, unreg_lost=False, by_id=True)
    (reg,) = result.registrations
    assert reg.status == "paired" and "FwpsCalloutUnregisterById0" in reg.status_reason


def test_no_unregistration_at_all_is_still_unpaired():
    result = _wfp(reg_lost=True, unreg_lost=False, with_unreg=False)
    assert result.registrations[0].status == "unpaired"


@pytest.mark.parametrize("reg_lost,unreg_lost,same", list(itertools.product((False, True), repeat=3)))
def test_an_uncertain_key_on_either_side_never_decides_the_pairing(reg_lost, unreg_lost, same):
    """Property over both sides: paired only when both keys are certain and equal, UNPAIRED only when both are
    certain and differ; any uncertain key leaves the registration undetermined."""
    result = _wfp(reg_lost, unreg_lost, KEY if same else OTHER)
    (reg,) = result.registrations
    if reg_lost or unreg_lost:
        assert reg.status == "undetermined", reg.status_reason
    else:
        assert reg.status == ("paired" if same else "unpaired"), reg.status_reason
    for identity in reg.identities + [u.identity for u in result.unregistrations if u.identity]:
        assert not str(identity[1]).endswith((UNCERTAIN_TEXT, WRITABLE_TEXT))


def test_every_value_of_a_lossy_decode_is_marked_never_a_fact():
    """Class invariant: a structure decoded while its run-time stores were lost shows no confident fact."""
    image = Image()
    t, r, d = image.text, image.rdata, image.data_section
    ob_registration(image, d, operations=[(r + 0xF00, 1, t + 0x10, t + 0x20)])
    flt_registration(image, d + 0x800, callbacks={"flt_unload": t + 0x30}, operations=[(0, 0, t + 0x40, 0)],
                     contexts=[(1, 0, t + 0x50, 16, b"Tag1", 0, 0)])
    wfp_callout(image, d + 0x1800, key=KEY, classify=t + 0x60)

    def stores(address, length):
        return [StoreLoss("the code that stores into it could not be read")]

    memory = Memory(image.read, stores=stores)
    sites = [site("ObRegisterCallbacks", t, c(d), c(d + 0x1900)),
             site("FltRegisterFilter", t + 1, UNK, c(d + 0x800), c(d + 0x1908)),
             site("FwpsCalloutRegister3", t + 2, UNK, c(d + 0x1800), c(d + 0x1910))]
    result = analyze(sites, memory, lambda a: None)
    assert len(result.registrations) == 3
    for reg in result.registrations:
        assert reg.details[STORES_KEY], reg.site.api
        assert reg.callbacks and all(not is_fact(cb) and not is_confirmed(cb) and cb.uncertain for cb in reg.callbacks)
        for cb in reg.callbacks:
            assert cb.detail == "" or cb.detail.endswith(UNCERTAIN_TEXT) or UNCERTAIN_TEXT in cb.detail, cb
    ob = result.registrations[0]
    assert ob.details["Altitude"].endswith(UNCERTAIN_TEXT)
    assert result.registrations[2].details["calloutKey"].endswith(UNCERTAIN_TEXT)


def test_a_clean_decode_has_no_stores_marker():
    image = Image()
    t = image.text
    wfp_callout(image, image.rdata, key=KEY, classify=t + 0x60)
    result = analyze([site("FwpsCalloutRegister3", t, UNK, c(image.rdata), c(image.data_section))], image.memory())
    (reg,) = result.registrations
    assert STORES_KEY not in reg.details and reg.uncertain_identities == [] and reg.details["calloutKey"] == KEY


# unresolved run-time scalars


def _unresolved_image():
    image = Image()
    t, r, d = image.text, image.rdata, image.data_section
    flt = r
    flt_registration(image, flt, operations=[(0, 0, t + 0x10, 0)], contexts=[(1, 0, t + 0x20, 16, b"Tag1", 0, 0)])
    ops, ctx = flt + 0x100, flt + 0x600
    image.stores += [(flt + 4, 4, UNK), (ops + 4, 4, ld(d + 0x700)), (ctx + 16, 8, UNK), (ctx + 24, 4, ld(d + 0x708))]
    ob = r + 0x1000
    ob_registration(image, ob, operations=[(r + 0x1F00, 1, t + 0x30, 0)])
    image.stores.append((ob + 0x100 + 8, 4, UNK))
    callout = r + 0x1800
    wfp_callout(image, callout, key=KEY, classify=t + 0x40)
    image.stores.append((callout + 16, 4, ld(d + 0x710)))
    sites = [site("FltRegisterFilter", t, UNK, c(flt), c(d)),
             site("ObRegisterCallbacks", t + 1, c(ob), c(d + 8)),
             site("FwpsCalloutRegister3", t + 2, UNK, c(callout), c(d + 0x10))]
    return analyze(sites, image.memory(), lambda a: None)


def test_every_unresolved_run_time_scalar_is_listed_under_unresolved():
    """The reviewed repro: these six fields were a bare 'unresolved' and only a note; reg.unresolved stayed empty."""
    flt, ob, wfp = _unresolved_image().registrations
    assert flt.details["Flags"] == [UNRESOLVED] and "Flags" in flt.details[RUNTIME_KEY]
    operation, context = flt.details["Operations"][0], flt.details["Contexts"][0]
    assert operation["Flags"] == [UNRESOLVED] and context["Size"] == UNRESOLVED and context["PoolTag"] == UNRESOLVED
    assert ob.details["Operations"][0]["Operations"] == [UNRESOLVED]
    assert wfp.details["flags"] == [UNRESOLVED] and wfp.details[RUNTIME_KEY] == ["flags"]
    expected = [(flt, ["Flags is stored at run time from an unresolved value",
                      "Flags of operation entry 0 is stored at run time from the global at",
                      "Size of context entry 0 is stored at run time from an unresolved value",
                      "PoolTag of context entry 0 is stored at run time from the global at"]),
                (ob, ["Operations of operation entry 0 is stored at run time from an unresolved value"]),
                (wfp, ["flags is stored at run time from the global at"])]
    for reg, prefixes in expected:
        for prefix in prefixes:
            assert any(item.startswith(prefix) for item in reg.unresolved), (prefix, reg.unresolved)


def _leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, path + (key,))
    elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        for index, item in enumerate(value):
            yield from _leaves(item, path + (index,))
    else:
        yield path, value


def test_every_shown_unresolved_value_has_an_unresolved_item():
    """Class invariant: no detail shows an unresolved value without a matching item under ``reg.unresolved``."""
    for reg in _unresolved_image().registrations:
        shown = [path for path, value in _leaves(reg.details)
                 if value in (UNRESOLVED, UNRESOLVED_RUNTIME, [UNRESOLVED], "set at run time")]
        assert shown, reg.site.api
        for path in shown:
            key = path[-1]
            assert any(item.startswith(str(key)) or f"{key} of" in item for item in reg.unresolved), (path, reg.unresolved)


def test_a_site_comment_counts_every_unresolved_field():
    result = _unresolved_image()
    comments = adapter._site_comments(result)
    for reg in result.registrations:
        (_start, lines) = comments[reg.site.address]
        assert any(f"; {len(reg.unresolved)} unresolved" in line for line in lines), lines


def test_an_unnamed_static_object_type_keeps_its_address():
    """The reviewed repro: a static, non-NULL ObjectType without a symbol was shown as 'unresolved'."""
    image = Image()
    r = image.rdata
    ob_registration(image, r, operations=[(r + 0xF00, 1, image.text + 0x10, 0)])
    result = analyze([site("ObRegisterCallbacks", image.text, c(r), c(image.data_section))], image.memory(),
                     lambda a: None)
    (reg,) = result.registrations
    assert reg.details["Operations"][0]["ObjectType"] == f"{r + 0xF00:#x}"
    assert reg.callbacks[0].detail.startswith(f"{r + 0xF00:#x}")


def test_an_object_type_set_at_run_time_from_an_unnamed_value_is_listed_as_unresolved():
    image = Image()
    r, d = image.rdata, image.data_section
    ob_registration(image, d, operations=[(0, 1, image.text + 0x10, 0)])
    image.stores.append((d + 0x100, 8, UNK))
    result = analyze([site("ObRegisterCallbacks", image.text, c(d), c(d + 0x900))], image.memory())
    (reg,) = result.registrations
    assert reg.details["Operations"][0]["ObjectType"] == "set at run time"
    assert any(item.startswith("ObjectType of operation entry 0 is stored at run time") for item in reg.unresolved)


# one element never aborts a pass


def test_a_record_that_is_not_a_callsite_is_skipped():
    good = site("PsSetLoadImageNotifyRoutine", 0x10, c(0x1000))
    result = analyze([object(), good, "x"])  # type: ignore[list-item]
    assert len(result.registrations) == 1 and result.partial
    assert sum("not a CallSite; it is skipped" in w for w in result.warnings) == 2
    with pytest.raises(TypeError):
        analyze([object()])  # type: ignore[list-item]


def test_many_invalid_records_are_summarised(monkeypatch):
    monkeypatch.setattr(inventory_module, "_UNKNOWN_LISTED", 2)
    result = analyze([1, 2, 3, site("PsSetLoadImageNotifyRoutine", 0x10, c(0x1000))])  # type: ignore[list-item]
    assert sum("not a CallSite; it is skipped" in w for w in result.warnings) == 2  # two listed, then a summary
    assert any(w.startswith("3 records that are not CallSite records") for w in result.warnings)


def test_a_failure_pairing_one_registration_leaves_the_others_paired(monkeypatch):
    real = pairing_module._pair_one

    def flaky(registration, index):
        if registration.site.address == 0x20:
            raise RuntimeError("injected pairing failure")
        real(registration, index)

    monkeypatch.setattr(pairing_module, "_pair_one", flaky)
    sites = [site("PsSetLoadImageNotifyRoutine", 0x10, c(0x1000)), site("PsSetLoadImageNotifyRoutine", 0x20, c(0x2000)),
             site("PsRemoveLoadImageNotifyRoutine", 0x30, c(0x1000))]
    result = analyze(sites)
    first, second = result.registrations
    assert first.status == "paired"
    assert second.status == "undetermined" and "injected pairing failure" in second.status_reason
    assert result.partial and any("PsSetLoadImageNotifyRoutine at 0x20: pairing this registration failed" in w
                                  for w in result.warnings)


def test_pair_without_a_problem_list_still_completes(monkeypatch):
    monkeypatch.setattr(pairing_module, "_pair_one", lambda registration, index: 1 / 0)
    sites = [site("PsSetLoadImageNotifyRoutine", 0x10, c(0x1000))]
    regs = analyze(sites).registrations
    regs[0].status = "x"
    assert pairing_module.pair(regs, []) is True and regs[0].status == "undetermined"


def test_the_shared_guard_words_its_failures():
    from kernel_callback_inventory.core.errors import ParseError, attempt, failure_reason
    assert attempt(lambda: 3) == (3, None)
    value, failure = attempt(lambda: 1 / 0)
    assert value is None and isinstance(failure, ZeroDivisionError)
    assert failure_reason(failure) == "internal error (ZeroDivisionError: division by zero)"
    assert failure_reason(ParseError("bad", "here")) == "bad (at here)"
    assert inventory_module._attempt is attempt and inventory_module._reason is failure_reason


def test_a_callsite_is_the_only_record_type():
    assert analyze([CallSite("NotAnApi", 0x10)]).empty


# the apply warning sink


@pytest.fixture()
def driver():
    return Driver()


def test_apply_cancel_messages_are_logged_at_warn_when_they_occur(driver):
    scan = adapter.scan(driver.bv)
    bn.LOG.clear()
    applied = adapter.apply_results(driver.bv, scan, adapter.ApplyOptions(), cancelled=lambda: True)
    for message in applied.warnings:
        if "cancelled" in message:
            assert ("warn", message, adapter.LOGGER_NAME) in bn.LOG, message
    assert any("applying was cancelled; at least" in w for w in applied.warnings)
    assert any("no call site was annotated" in w for w in applied.warnings)


def test_annotate_cancel_message_is_logged_at_warn(driver):
    calls = []
    scan = adapter.scan(driver.bv)

    def cancel_late():
        calls.append(1)
        return len(calls) > len(scan.plans) + 2

    bn.LOG.clear()
    applied = adapter.apply_results(driver.bv, scan, adapter.ApplyOptions(), cancelled=cancel_late)
    (message,) = [w for w in applied.warnings if w.startswith("annotating was cancelled")]
    assert ("warn", message, adapter.LOGGER_NAME) in bn.LOG


def test_the_uncertain_identity_lookup_is_memoized_per_scope_and_kind():
    """Bounded: many registrations with an uncertain key compute the unregistrations of that kind once."""
    image = Image()
    t, d = image.text, image.data_section
    for index in range(5):
        wfp_callout(image, d + 0x100 * index, key=KEY, classify=t + 0x50)
    image.put(d + 0x800, guid_bytes(OTHER))

    def stores(address, length):
        return [StoreLoss("capped")] if address < d + 0x700 else []

    memory = Memory(image.read, stores=stores, writable=lambda a: a >= d)
    sites = [site("FwpsCalloutRegister3", t + index, UNK, c(d + 0x100 * index), UNK) for index in range(5)]
    sites.append(site("FwpsCalloutUnregisterByKey0", t + 0x10, c(d + 0x800)))
    result = analyze(sites, memory)
    assert [reg.status for reg in result.registrations] == ["undetermined"] * 5
    index = pairing_module._Index(result.registrations, result.unregistrations)
    first = index.of_kinds("wfp", ["guid"])
    computed = index.computed
    assert index.of_kinds("wfp", ["guid", "guid"]) is first and index.computed == computed and first == [0]
