"""Graceful per-element degradation: every Binary Ninja access that fails is a reported problem, never an abort.

The adapter routes every per-element access (an IL read, a symbol, a segment, a
function, an edit) through one guard, :func:`bn_adapter._guarded`, with a scan's
:class:`~bn_adapter.Losses` or an edit's :class:`~bn_adapter.Problems`.  The sweep
below makes EVERY attribute and method of every stand-in class the adapter reads
raise in turn, and every method of the view raise in turn, then runs the whole
command path (scan, apply, store, remove).  The invariants:

* no exception leaves the adapter: each step completes;
* when the injected failure fired, it is reported: a warn-level log line exists and
  the scan, the apply or the remove carries a problem (a warning or a partial mark);
* a user, PDB or export name is never replaced (checked by ``test_adapter_faults``).
"""

from __future__ import annotations

import binaryninja as bn
import pytest

from kernel_callback_inventory import bn_adapter as adapter
from test_adapter import Driver
from test_adapter_faults import _CLASSES, _INSTANCE_ATTRIBUTES, _attributes

#: Attributes whose failure the adapter is right not to report: it never reads them, or the failure changes
#: nothing the plugin shows (each with the reason).
_NOT_REPORTED = {
    "core_ui_enabled": "a UI probe; False is the safe answer",
}


def _injector(cls, name, fired):
    import inspect

    current = inspect.getattr_static(cls, name, None)
    is_property = isinstance(current, property) or name in _INSTANCE_ATTRIBUTES.get(cls, ())
    if isinstance(current, (classmethod, staticmethod)):
        return None

    def fail(*args, **kwargs):
        fired.append(name)
        raise RuntimeError(f"injected {cls.__name__}.{name}")

    return property(fail) if is_property else fail


CASES = [(cls, name) for cls in _CLASSES for name in _attributes(cls)]


def _run_all(bv):
    """Scan, apply, store and remove; returns (scan result, apply result, remove problems)."""
    result = adapter.scan(bv)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    adapter.store_state(bv, "T", result, applied)
    removed = []
    adapter.remove_annotations(bv, problems=removed)
    return result, applied, removed


@pytest.mark.parametrize("cls,name", CASES, ids=[f"{c.__name__}.{n}" for c, n in CASES])
def test_every_failing_access_is_reported_and_never_aborts(monkeypatch, cls, name):
    driver = Driver()
    fired = []
    injected = _injector(cls, name, fired)
    if injected is None:
        pytest.skip("a class-level helper of the stand-in, not a view read")
    bn.LOG.clear()
    with monkeypatch.context() as patch:
        patch.setattr(cls, name, injected, raising=False)
        result, applied, removed = _run_all(driver.bv)  # never raises
    if not fired or name in _NOT_REPORTED:
        return
    assert any(level == "warn" for level, _text, _logger in bn.LOG), (cls.__name__, name)
    assert result.inventory.partial or applied.warnings or removed, (cls.__name__, name)


class _Faulty:
    """A view whose one method raises (and records that it was called)."""

    def __init__(self, view, name, fired):
        self._view, self._name, self._fired = view, name, fired

    def __getattr__(self, attribute):
        if attribute == self._name:
            def fail(*args, **kwargs):
                self._fired.append(attribute)
                raise RuntimeError(f"injected view.{attribute}")
            return fail
        return getattr(self._view, attribute)


_VIEW_METHODS = sorted(name for name in dir(bn.BinaryView)
                       if not name.startswith("_") and callable(getattr(bn.BinaryView, name, None)))


@pytest.mark.parametrize("name", _VIEW_METHODS)
def test_every_failing_view_method_is_reported_and_never_aborts(name):
    driver = Driver()
    fired = []
    view = _Faulty(driver.bv, name, fired)
    bn.LOG.clear()
    result, applied, removed = _run_all(view)
    if not fired or name in _NOT_REPORTED:
        return
    assert any(level == "warn" for level, _text, _logger in bn.LOG), name
    assert result.inventory.partial or applied.warnings or removed, name


def test_an_apply_failure_skips_only_its_element(monkeypatch):
    """One function whose rename fails: every other plan is still renamed and every site annotated."""
    clean = Driver()
    baseline = adapter.apply_results(clean.bv, adapter.scan(clean.bv), adapter.ApplyOptions())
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
    assert driver.pre in dict(baseline.names) and applied.renamed == baseline.renamed - 1
    assert applied.comment_sites == baseline.comment_sites and applied.tags == baseline.tags
    assert any(w.startswith(f"could not rename {driver.pre:#x}") for w in applied.warnings)
    assert applied.comment_sites and not applied.cancelled


def test_a_failing_function_read_keeps_a_tag_record_for_a_later_run(monkeypatch):
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
    tags = adapter.stored_state(bv)["tag_sites"]
    assert tags
    monkeypatch.setattr(bn.BinaryView, "get_function_at", lambda self, address: 1 / 0)
    problems = []
    adapter.remove_annotations(bv, problems=problems)
    assert adapter.stored_state(bv)["tag_sites"] == tags  # never dropped on a failed read
    assert any("reading the function at" in p for p in problems)


def test_an_unreadable_symbol_name_keeps_the_name_record(monkeypatch):
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
    names = adapter.stored_state(bv)["names"]
    assert names
    monkeypatch.setattr(bn.CoreSymbol, "raw_name", property(lambda self: 1 / 0), raising=False)
    problems = []
    assert adapter.remove_annotations(bv, problems=problems)[2] == 0
    assert adapter.stored_state(bv)["names"] == names
    assert any("could not remove the name" in p for p in problems)


def test_problems_word_their_failure_and_log_at_warn():
    problems = adapter.Problems()
    bn.LOG.clear()
    assert adapter._guarded(problems, "reading x", lambda: 1 / 0, 7) == 7
    assert adapter._guarded(problems, lambda exc: f"custom {type(exc).__name__}", lambda: 1 / 0, None) is None
    assert problems.warnings == ["reading x failed (ZeroDivisionError: division by zero)", "custom ZeroDivisionError"]
    assert problems.partial and [level for level, _t, _l in bn.LOG] == ["warn", "warn"]
    shared = []
    adapter.Problems(shared).note("n")
    assert shared == ["n"]


# the analysis core: one guard per element

from builders import UNK, c, flt_registration, site  # noqa: E402
from builders import ob_registration as ob_module_registration  # noqa: E402
from kernel_callback_inventory.core import inventory as inventory_module  # noqa: E402
from kernel_callback_inventory.core import ob_decode as ob_module  # noqa: E402
from kernel_callback_inventory.core.memory import Memory  # noqa: E402
from kernel_callback_inventory.core.model import Inventory  # noqa: E402
from test_invariant_provenance import _texts_image  # noqa: E402

#: Every per-element access of the core: the image reads and checks of ``Memory`` and every decoder, string reader,
#: name lookup and pass the analysis calls.
_MEMORY_METHODS = ("read", "reader", "overlay", "field", "scalar", "require_filled", "require_static", "unfilled",
                   "string_inits", "initialized_within", "writable_at", "ranges_writable", "set_string_inits", "trace")
_MODULE_CALLS = [(inventory_module, name) for name in (
    "decode_ob_registration", "decode_flt_registration", "decode_wfp_callout", "read_unicode_string", "read_guid",
    "read_ascii_z", "read_object_attributes_name", "read_utf16_z", "operation_names", "pair", "empty_altitude_note")]
_MODULE_CALLS += [(ob_module, "symbol_label"), (ob_module, "read_unicode_string")]
CORE_CASES = [("Memory", name) for name in _MEMORY_METHODS] + [(module.__name__.rsplit(".", 1)[-1], name)
                                                                for module, name in _MODULE_CALLS]


def _core_sites():
    image, sites, _pieces = _texts_image()
    t = image.text
    flt_registration(image, image.rdata + 0xC00, callbacks={"flt_unload": t + 0x70}, operations=[(0, 0, t + 0x30, 0)])
    d = image.data_section
    # An OB registration with an object type and an all-zero header whose Altitude RtlInitUnicodeString fills, and
    # an empty Cm altitude: every access of the decoders is reached.
    ob_module_registration(image, image.rdata + 0x1000, operations=[(image.rdata + 0x1F00, 1, t + 0x10, 0)])
    image.utf16z(image.rdata + 0x1200, "325000")
    image.u16(image.rdata + 0x1300, 0)
    image.u16(image.rdata + 0x1302, 2)
    image.ptr(image.rdata + 0x1308, image.rdata + 0x1200)
    sites = sites + [site("FltRegisterFilter", t + 8, UNK, c(image.rdata + 0xC00), c(d + 0x40)),
                     site("FltUnregisterFilter", t + 9, c(0)),
                     site("FwpsCalloutUnregisterByKey0", t + 10, c(image.rdata + 0xB00)),
                     site("ObUnRegisterCallbacks", t + 11, UNK),
                     site("ObRegisterCallbacks", t + 12, c(image.rdata + 0x1000), c(d + 0x48)),
                     site("RtlInitUnicodeString", t + 13, c(d + 0x408), c(image.rdata + 0x1200)),
                     site("ObRegisterCallbacks", t + 14, c(d + 0x400), c(d + 0x50)),
                     site("CmRegisterCallbackEx", t + 15, c(t + 0x20), c(image.rdata + 0x1300), UNK, UNK, c(d + 0x58))]
    return image, sites


@pytest.mark.parametrize("owner,name", CORE_CASES, ids=[f"{o}.{n}" for o, n in CORE_CASES])
def test_every_failing_core_access_skips_only_its_element(monkeypatch, owner, name):
    image, sites = _core_sites()
    baseline = inventory_module.analyze(sites, image.memory(writable=lambda a: False), lambda a: f"sym_{a:x}")
    assert not baseline.partial and len(baseline.registrations) >= 6
    fired = []

    def fail(*args, **kwargs):
        fired.append(name)
        raise RuntimeError(f"injected {owner}.{name}")

    target = Memory if owner == "Memory" else next(m for m, n in _MODULE_CALLS
                                                    if n == name and m.__name__.endswith(owner))
    monkeypatch.setattr(target, name, fail)
    result = inventory_module.analyze(sites, image.memory(writable=lambda a: False), lambda a: f"sym_{a:x}")
    assert isinstance(result, Inventory)  # the analysis completed
    assert fired, f"{owner}.{name} was never called: the case list is stale"
    assert result.partial and result.warnings, (owner, name)
    assert any(f"injected {owner}.{name}" in w for w in result.warnings), result.warnings
    # Only the elements that used the failing access are lost: the analysis keeps everything it could decode.
    assert len(result.registrations) + len(result.unregistrations) >= 1 or name in ("set_string_inits",)
