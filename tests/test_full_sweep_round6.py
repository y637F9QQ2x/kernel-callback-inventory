"""Full-sweep round 6: each finding as a regression test, plus the invariants that keep its class from recurring.

* Fact provenance: a registration is UNPAIRED only when no call site was lost.  Every way a site can be lost (a
  failed read of code references or symbols, a cap, a cancel, a record that is not a call site, a site whose
  analysis failed) reaches the single :func:`pairing._unpaired` verdict, which then says ``undetermined`` with the
  loss as the reason; the unpaired count of a partial report is exact (never "at least N").
* Fact provenance: a name in the plugin's own pattern is replaced only when the stored state records that the
  plugin gave it (a user who picked such a name keeps it; an unreadable record replaces none).
* Bounded: a per-element cap reached while resolving a run-time store (the dominator cap) reaches the core as a
  StoreLoss and the scan's "at least N" warnings; 'Remove Annotations' lists the view's comments through a capped,
  polled loop.
"""

from __future__ import annotations

from types import SimpleNamespace

import binaryninja as bn
import pytest

from builders import UNK, c, site
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core import inventory as inventory_module
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.naming import is_default_name
from kernel_callback_inventory.core.pairing import pair
from kernel_callback_inventory.core.report import PARTIAL_TEXT, markdown_report, plaintext_report, to_json
from test_adapter import Driver


@pytest.fixture
def driver():
    return Driver()


def _losing_code_refs(monkeypatch, address):
    """Make reading the code references of ``address`` (only) fail."""
    real = bn.BinaryView.get_code_refs

    def get_code_refs(self, addr, *args, **kwargs):
        if addr == address:
            raise RuntimeError("injected code reference failure")
        return real(self, addr, *args, **kwargs)
    monkeypatch.setattr(bn.BinaryView, "get_code_refs", get_code_refs)


# a lost site is never a false UNPAIRED


def test_a_failed_read_of_the_unregistration_refs_is_undetermined_not_unpaired(driver, monkeypatch):
    baseline = {reg.site.api: reg.status for reg in adapter.scan(Driver().bv).inventory.registrations}
    assert baseline["FltRegisterFilter"] == "paired"
    _losing_code_refs(monkeypatch, driver.iat["FltUnregisterFilter"])
    result = adapter.scan(driver.bv)
    inventory = result.inventory
    assert inventory.partial
    flt = next(reg for reg in inventory.registrations if reg.site.api == "FltRegisterFilter")
    assert flt.status == "undetermined"
    assert "no FltUnregisterFilter call was found" in flt.status_reason
    assert adapter.SITES_LOST_TEXT in flt.status_reason and "may have been missed" in flt.status_reason
    assert inventory.unpaired() == []
    markdown = markdown_report(inventory, "T", result.plans)
    plain = plaintext_report(inventory, "T", result.plans)
    for text in (markdown, plain):
        assert "UNPAIRED" not in text.replace(PARTIAL_TEXT, "")
        assert " 0 unpaired registrations" in text and "at least 0 unpaired" not in text
        assert PARTIAL_TEXT in text
    assert all(reg["pairing"] != "unpaired" for reg in to_json(inventory, result.plans)["registrations"])
    comments = [line for _start, lines in adapter._site_comments(inventory).values() for line in lines]
    assert not any("pairing unpaired" in line for line in comments)
    assert any("FltRegisterFilter" in line and "pairing undetermined" in line for line in comments)


def test_any_lost_unregistration_api_leaves_no_registration_unpaired(monkeypatch):
    """Property: whichever API's references cannot be read, nothing is UNPAIRED (a fault-injection sweep)."""
    for api in Driver().iat:
        driver = Driver()
        with monkeypatch.context() as patch:
            _losing_code_refs(patch, driver.iat[api])
            inventory = adapter.scan(driver.bv).inventory
        assert inventory.partial, api
        assert inventory.unpaired() == [], api


def test_without_a_loss_an_unpaired_registration_is_still_a_fact():
    reg = site("FltRegisterFilter", 0x140001010, UNK, c(0x140003000), c(0x140005000))
    inventory = analyze([reg])
    assert [r.status for r in inventory.registrations] == ["unpaired"] and not inventory.partial
    assert "at least" not in markdown_report(inventory, "T").split("unpaired registrations")[0].split(",")[-1]


@pytest.mark.parametrize("how", ["caller", "record", "site_cap", "input_cap", "site_failed"])
def test_every_core_site_loss_turns_unpaired_into_undetermined(how, monkeypatch):
    reg = site("FltRegisterFilter", 0x140001010, UNK, c(0x140003000), c(0x140005000))
    other = site("PsSetLoadImageNotifyRoutine", 0x140001020, c(0x140002000))
    sites = [reg, other]
    kwargs = {}
    if how == "caller":
        kwargs["sites_lost"] = "the caller lost sites"
    elif how == "record":
        sites = [reg, "not a call site", other]
    elif how == "site_cap":
        monkeypatch.setattr(inventory_module, "MAX_SITES", 1)
    elif how == "input_cap":
        monkeypatch.setattr(inventory_module, "MAX_INPUT_SITES", 1)
    else:
        real = inventory_module._Analysis.register

        def register(self, call, spec, objects):
            if call.api == "PsSetLoadImageNotifyRoutine":
                raise RuntimeError("injected decode failure")
            return real(self, call, spec, objects)
        monkeypatch.setattr(inventory_module._Analysis, "register", register)
    inventory = analyze(sites, **kwargs)
    assert inventory.partial
    assert inventory.registrations and inventory.unpaired() == []
    first = inventory.registrations[0]
    assert first.status == "undetermined" and "may have been missed" in first.status_reason


def test_pair_gives_unpaired_only_through_the_single_verdict():
    reg = site("FltRegisterFilter", 0x140001010, UNK, c(0x140003000), c(0x140005000))
    registrations = analyze([reg]).registrations
    assert pair(registrations, [], missing="sites were lost")
    assert registrations[0].status == "undetermined"
    assert registrations[0].status_reason.endswith(
        "but sites were lost, so an unregistration that undoes it may have been missed")
    assert pair(registrations, [])
    assert registrations[0].status == "unpaired"


def test_a_cancelled_site_scan_is_a_site_loss(driver):
    calls = iter(range(10_000))
    result = adapter.scan(driver.bv, cancelled=lambda: next(calls) == 1)
    assert result.inventory.partial and result.inventory.unpaired() == []


# a per-element cap inside a store read


def test_a_dominator_cap_inside_a_store_read_reaches_the_tally_and_the_scan(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_DOMINATORS", 3)
    def_block = SimpleNamespace(start=0x100)
    blocks = [SimpleNamespace(start=0x200 + i) for i in range(adapter.MAX_DOMINATORS + 5)] + [def_block]
    use = SimpleNamespace(instr_index=9, il_basic_block=SimpleNamespace(start=0x900, dominators=blocks))
    definition = SimpleNamespace(instr_index=1, il_basic_block=def_block)
    parent = adapter.Losses()
    tally = adapter._Tally(parent)
    with adapter._collecting(tally):
        assert adapter._dominates(definition, use) is False
    assert tally.lost and "more than 3 dominators" in tally.lost[0] and tally.partial
    assert parent.partial
    assert any("more than 3 dominators" in w and "at least 1" in w for w in parent.finish())
    orphan = adapter._Tally(None)
    bn.LOG.clear()
    orphan.capped("a cap")
    assert orphan.lost == ["a cap"] and any(level == "warn" and "a cap" in text for level, text, _l in bn.LOG)


# Remove Annotations lists comments bounded


def test_the_comment_listing_is_capped_with_at_least_n(driver, monkeypatch):
    bv = driver.bv
    for offset in range(4):
        bv.set_comment_at(driver.entry + 0x310 + offset, "[kcb] stale view comment")
    monkeypatch.setattr(adapter, "MAX_COMMENT_SCAN", 2)
    problems = []
    adapter.remove_annotations(bv, problems=problems)
    assert any("only the first 2 comments" in p and "at least 3 comments" in p for p in problems)
    cleared = [bv.get_comment_at(driver.entry + 0x310 + offset) for offset in range(4)]
    assert cleared.count("") == 2


def test_the_comment_listing_polls_cancellation(driver, monkeypatch):
    bv = driver.bv
    for offset in range(3 * adapter.PROGRESS_EVERY):
        bv.set_comment_at(driver.entry + 0x400 + offset, "[kcb] stale view comment")
    polls = []

    def cancelled():
        polls.append(1)
        return len(polls) > 1
    problems = []
    adapter.remove_annotations(bv, cancelled=cancelled, problems=problems)
    assert any("listing the view's comments was cancelled" in p for p in problems)
    assert len(polls) <= 3


def test_comment_listing_reads_a_plain_iterable_of_pairs():
    bv = SimpleNamespace(address_comments=[(0x10, "[kcb] x"), (0x20, "user")])
    assert adapter._commented_sites(bv, adapter._Stop(None), adapter.Problems()) == {0x10}


# a user name in the plugin's pattern


def test_a_user_name_in_the_plugin_pattern_is_kept_when_not_recorded():
    assert is_default_name("FltPreMyHook_140001000", 0x140001000)  # the pattern alone (no record known)
    assert not is_default_name("FltPreMyHook_140001000", 0x140001000, given=set())
    assert not is_default_name("ProcessNotify_140001000", 0x140001000, given={(0x140001000, "Other_140001000")})
    assert is_default_name("ProcessNotify_140001000", 0x140001000, given={(0x140001000, "ProcessNotify_140001000")})
    assert is_default_name("sub_140001000", 0x140001000, given=set()) and is_default_name(None, 0x10, given=set())


def test_a_scan_never_renames_a_user_name_in_the_plugin_pattern(driver):
    bv = driver.bv
    user = f"FltPreMyHook_{driver.pre:X}"
    bv.create_user_function(driver.pre)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, driver.pre, user))
    result = adapter.scan(bv)
    plan = next(p for p in result.plans if p.address == driver.pre)
    assert not plan.default_named and plan.new_name is None
    adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert bv.get_symbol_at(driver.pre).name == user


def test_a_name_the_plugin_recorded_is_still_updated_on_a_rescan(driver):
    bv = driver.bv
    result = adapter.scan(bv)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    adapter.store_state(bv, "T", result, applied)
    address, name = applied.names[0]
    assert bv.get_symbol_at(address).name == name
    plan = next(p for p in adapter.scan(bv).plans if p.address == address)
    assert plan.default_named and plan.current_name == name


def test_an_unreadable_record_replaces_no_pattern_name(driver, monkeypatch):
    bv = driver.bv
    result = adapter.scan(bv)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    adapter.store_state(bv, "T", result, applied)
    address, name = applied.names[0]

    def broken(_key):
        raise RuntimeError("injected metadata failure")
    monkeypatch.setattr(bv, "query_metadata", broken, raising=False)
    bn.LOG.clear()
    plan = next(p for p in adapter.scan(bv).plans if p.address == address)
    assert not plan.default_named and plan.current_name == name
    assert any(level == "warn" and "could not read the stored state" in text for level, text, _l in bn.LOG)


def test_apply_rechecks_against_the_planned_name_only(driver):
    bv = driver.bv
    result = adapter.scan(bv)
    plan = next(p for p in result.plans if p.address == driver.pre and p.new_name)
    bv.create_user_function(driver.pre)
    user = f"FltPreMine_{driver.pre:X}"
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, driver.pre, user))
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert bv.get_symbol_at(driver.pre).name == user
    assert (plan.address, plan.new_name) not in applied.names
    assert any("was renamed to" in w and user in w for w in applied.warnings)


def test_the_unpaired_verdict_is_given_in_one_place_only():
    """Invariant: only pairing._unpaired sets ``status = "unpaired"`` (so every verdict sees the site losses)."""
    import ast
    from pathlib import Path

    package = Path(__file__).resolve().parent.parent / "kernel_callback_inventory"
    found = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and \
                        node.value.value == "unpaired" and \
                        any(isinstance(t, ast.Attribute) and t.attr == "status" for t in node.targets):
                    found.append((path.name, function.name))
    assert found == [("pairing.py", "_unpaired")]
