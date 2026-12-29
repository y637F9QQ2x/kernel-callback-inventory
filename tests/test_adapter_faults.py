"""Fault-injection sweeps over every attribute of the Binary Ninja stand-in, plus the re-inspection repros.

Each sweep makes one class attribute raise (or answer ``None``) and runs the whole
command path: scan, apply, store and remove.  The properties asserted are the suite's
quality bar: no exception leaves the adapter, a name the user, a PDB or an export gave
is never replaced on a failed read, and every loss is reported.
"""

from __future__ import annotations

import inspect
import itertools
import json

import binaryninja as bn
import pytest

from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core.inventory import RUNTIME_KEY, UNCERTAIN_TEXT
from kernel_callback_inventory.core.naming import UNREADABLE_NAME
from test_adapter import Driver

#: The stand-in classes whose instances the adapter reads (views, functions, symbols, IL, segments ...).
_CLASSES = (bn.BinaryView, bn.Function, bn.CoreSymbol, bn.Symbol, bn.Segment, bn.Platform, bn.Architecture,
            bn.MediumLevelILFunction, bn.MLIL, bn.LowLevelILInstruction, bn.ReferenceSource, bn.TagType, bn.Tag,
            bn.RegisterValue, bn.Variable, bn.FileMetadata, bn.BasicBlock)
#: Attributes set in ``__init__`` (instance data) that the adapter reads; a class property shadows them.
_INSTANCE_ATTRIBUTES = {
    bn.BinaryView: ("platform", "arch"),
    bn.CoreSymbol: ("raw_name", "type", "address", "auto", "short_name", "full_name"),
    bn.Segment: (),
    bn.Platform: ("name", "arch"),
    bn.Architecture: ("name", "address_size"),
    bn.ReferenceSource: ("function", "address", "arch"),
    bn.RegisterValue: ("type", "value"),
}


def _attributes(cls):
    names = {name for name, _value in inspect.getmembers(cls) if not name.startswith("_")}
    names |= set(_INSTANCE_ATTRIBUTES.get(cls, ()))
    return sorted(names)


def _injection(cls, name, mode):
    current = inspect.getattr_static(cls, name, None)
    is_property = isinstance(current, property) or name in _INSTANCE_ATTRIBUTES.get(cls, ())

    def fail(*args, **kwargs):
        raise RuntimeError(f"injected {cls.__name__}.{name}")

    if is_property:
        return property(fail if mode == "raise" else (lambda self: None))
    if isinstance(current, (classmethod, staticmethod)):
        return None  # class-level helpers of the stand-in (registries), not view reads
    return fail if mode == "raise" else (lambda *args, **kwargs: None)


@pytest.fixture
def driver():
    return Driver()


SWEEP = [(cls, name, mode) for cls in _CLASSES for name in _attributes(cls) for mode in ("raise", "none")
         if _injection(cls, name, mode) is not None]
SWEEP_IDS = [f"{cls.__name__}.{name}:{mode}" for cls, name, mode in SWEEP]


def _named_symbol(driver):
    symbol = driver.bv.get_symbol_at(driver.named)
    return None if symbol is None else symbol.name


@pytest.mark.parametrize("cls,name,mode", SWEEP, ids=SWEEP_IDS)
def test_one_failing_attribute_never_aborts_a_command_or_renames_a_user_function(monkeypatch, cls, name, mode):
    """Property: scan, apply, store and remove never raise, and the user-named callback keeps its name and type."""
    driver = Driver()
    bv = driver.bv
    with monkeypatch.context() as patch:
        patch.setattr(cls, name, _injection(cls, name, mode), raising=False)
        result = adapter.scan(bv)
        applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
        adapter.store_state(bv, "T", result, applied)
        adapter.remove_annotations(bv)
        for plan in result.plans:
            if plan.address == driver.named:
                assert plan.new_name is None and not plan.default_named, plan
    assert _named_symbol(driver) == "MyReadPre"
    named = bv.get_function_at(driver.named)
    assert named is None or not named.has_user_type


# the re-inspection repros


def test_an_unreadable_name_is_never_replaced(driver, monkeypatch):
    """The blocker repro: a raising ``Function.symbol`` renamed MyReadPre to FltPreRead_... and retyped it."""
    bv = driver.bv
    with monkeypatch.context() as patch:
        patch.setattr(bn.Function, "symbol", property(lambda self: 1 / 0))
        bn.LOG.clear()
        result = adapter.scan(bv)
        (plan,) = [p for p in result.plans if p.address == driver.named]
        assert plan.current_name == UNREADABLE_NAME and plan.new_name is None and not plan.default_named
        assert result.inventory.partial
        assert any(w.startswith("reading the name of a callback function failed") for w in result.inventory.warnings)
        assert any(level == "warn" for level, _text, _logger in bn.LOG)
        adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert _named_symbol(driver) == "MyReadPre" and not bv.get_function_at(driver.named).has_user_type


@pytest.mark.parametrize("cls,name", [(bn.Function, "name"), (bn.CoreSymbol, "name"), (bn.CoreSymbol, "raw_name")])
def test_other_unreadable_names_are_never_replaced(driver, monkeypatch, cls, name):
    """A name read that fails is either answered by another read of the same name or leaves the function alone."""
    bv = driver.bv
    with monkeypatch.context() as patch:
        patch.setattr(cls, name, property(lambda self: 1 / 0), raising=False)
        result = adapter.scan(bv)
        for plan in result.plans:
            if plan.address == driver.named:
                assert plan.current_name in ("MyReadPre", UNREADABLE_NAME) and plan.new_name is None
        adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert _named_symbol(driver) == "MyReadPre" and not bv.get_function_at(driver.named).has_user_type


def test_a_symbol_whose_names_cannot_be_read_is_not_a_default_name(driver):
    class Nameless:
        @property
        def raw_name(self):
            raise RuntimeError("no raw name")

        name = raw_name

    class View:
        def get_function_at(self, address):
            return None

        def get_symbol_at(self, address):
            return Nameless()

    losses = adapter.Losses()
    assert adapter._name_of_function(View(), losses)(0x10) == UNREADABLE_NAME and losses.partial
    assert adapter._name_of_function(driver.bv)(driver.named) == "MyReadPre"
    assert adapter._name_of_function(driver.bv)(driver.pre) is None  # nothing there yet: may be created and named


def test_a_failing_segment_read_degrades_to_a_warning(driver, monkeypatch):
    """The major repro: a raising ``Segment.executable`` used to abort apply_results through the undo group."""
    bv = driver.bv
    result = adapter.scan(bv)
    monkeypatch.setattr(bn.Segment, "executable", property(lambda self: 1 / 0))
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert any("could not be read (ZeroDivisionError" in w and "no function created" in w for w in applied.warnings)
    assert not any("not in an executable segment" in w for w in applied.warnings)  # never mislabelled
    assert applied.comments and bv.undo_groups == 1  # the sites are still annotated, as one undo step
    monkeypatch.setattr(bn.BinaryView, "get_segment_at", lambda self, address: 1 / 0)
    applied = adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    assert any("the segment at" in w and "could not be read" in w for w in applied.warnings)


def test_a_failing_user_type_check_is_reported(driver, monkeypatch):
    bv = driver.bv
    result = adapter.scan(bv)
    monkeypatch.setattr(bn.Function, "has_user_type", property(lambda self: 1 / 0))
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert applied.typed == 0
    assert any(w.startswith("could not check whether the function at") and "no prototype applied" in w
               for w in applied.warnings)


def test_a_lost_run_time_store_is_charged_to_its_call_site(driver, monkeypatch):
    """The major repro: a failed IL read inside runtime_stores was only a global count, never tied to the site."""
    store_at = driver.image.text + 0x10  # the run-time store of PsProcessType into OB ObjectType
    original = bn.Function.get_llil_at

    def flaky(self, address, arch=None):
        if address == store_at:
            raise RuntimeError("injected IL failure")
        return original(self, address, arch)

    monkeypatch.setattr(bn.Function, "get_llil_at", flaky)
    inventory = adapter.scan(driver.bv).inventory
    (ob,) = [r for r in inventory.registrations if r.site.api == "ObRegisterCallbacks"]
    assert ob.details["Operations"][0]["ObjectType"] == "unresolved"
    assert any("run-time stores into" in n and "reading the IL of a code reference failed" in n for n in ob.notes)
    prefix = f"ObRegisterCallbacks at {ob.site.address:#x}: the run-time stores into"
    assert any(w.startswith(prefix) for w in inventory.warnings)
    assert inventory.partial


def test_a_lost_run_time_store_marks_a_text_uncertain(driver, monkeypatch):
    """A string read while run-time store data was lost is marked, so it is not shown as a plain fact."""
    real = adapter.runtime_stores

    def lossy(bv, address, length, losses=None):
        return [adapter.StoreLoss("injected loss")] + list(real(bv, address, length, losses))

    monkeypatch.setattr(adapter, "runtime_stores", lossy)
    inventory = adapter.scan(driver.bv).inventory
    (ex,) = [r for r in inventory.callback_objects if r["name"]]
    assert ex["name"].endswith(UNCERTAIN_TEXT)


def test_reference_caps_bound_memory(driver, monkeypatch):
    """The view's references are never all loaded when a cap applies: at most cap + 1 are taken."""
    taken = []

    def endless(*args, **kwargs):
        for index in itertools.count():
            taken.append(index)
            yield bn.ReferenceSource(None, None, index)

    monkeypatch.setattr(bn.BinaryView, "get_code_refs", endless)
    monkeypatch.setattr(adapter, "MAX_STORE_REFS", 5)
    losses = adapter.Losses()
    found = adapter.runtime_stores(driver.bv, driver.ob, 0x200, losses)
    assert len(taken) == 6 and losses.partial
    assert isinstance(found[0], adapter.StoreLoss) and "at least 6" in found[0].message
    taken.clear()
    monkeypatch.setattr(adapter, "MAX_REFS", 7)
    collected = adapter.collect_sites(driver.bv)
    assert len(taken) <= 8 * len(adapter.find_api_targets(driver.bv)) and collected.partial
    assert any("stopped at 7 code references" in w for w in collected.warnings)


def test_the_symbol_scan_polls_cancellation(driver, monkeypatch):
    monkeypatch.setattr(adapter, "SYMBOL_POLL_EVERY", 2)
    polls = []

    def cancel_on_second_poll():
        polls.append(1)
        return len(polls) > 1

    warnings = []
    targets = adapter.find_api_targets(driver.bv, warnings, cancel_on_second_poll)
    assert len(polls) == 2 and len(targets) <= 2
    assert warnings == ["the symbol scan was cancelled after 2 symbols; at least some registration APIs may have "
                        "been missed"]

    class Broken:
        def get_symbols(self):
            def symbols():
                yield from driver.bv.get_symbols()[:3]
                raise RuntimeError("listing failed")
            return symbols()

    warnings = []
    adapter.find_api_targets(Broken(), warnings)
    assert warnings and warnings[0].startswith("listing the symbols failed after 3 symbols")
    assert adapter.collect_sites(driver.bv, cancelled=lambda: True).partial


def test_run_time_scalars_reach_the_report(driver):
    """A run-time store into a scalar field is marked in the report and the JSON export."""
    fn = driver.bv.get_function_at(driver.entry)
    fn.set_mlil(list(fn.mlil.instructions) + [
        bn.MLIL("MLIL_STORE", driver.image.text + 0x3F0, dest=bn.const(driver.ob + 0x108), src=bn.const(1, "MLIL_CONST"),
                size=4)])
    result = adapter.scan(driver.bv)
    (ob,) = [r for r in result.inventory.registrations if r.site.api == "ObRegisterCallbacks"]
    assert ob.details["Operations"][0][RUNTIME_KEY] == ["ObjectType", "Operations"]
    assert any("Operations is set to 0x1 at run time (the image holds 0x3)" in n for n in ob.notes)
    payload = json.loads(adapter.store_state(driver.bv, "T", result, None)["json"])
    assert any(RUNTIME_KEY in entry for reg in payload["registrations"] for entry in reg["details"].get("Operations", ())
               if isinstance(entry, dict))


def test_reference_caps_are_passed_to_the_view(driver):
    """The view is asked for at most cap + 1 references; a view without ``max_items`` is still bounded."""
    asked = []

    class Counting:
        def get_code_refs(self, address, length=None, max_items=None):
            asked.append(max_items)
            return iter(range(100))

    assert adapter._code_refs(Counting(), 0, limit=4) == [0, 1, 2, 3, 4] and asked == [5]
    assert len(adapter._code_refs(Counting(), 0)) == 100 and asked == [5, None]

    class Older:
        def get_code_refs(self, address, length=None):
            return iter(range(100))

    assert adapter._code_refs(Older(), 0, 8, limit=2) == [0, 1, 2]
