"""Full-sweep round 3: each finding as a regression test, plus the invariants that keep its class from recurring.

* Fact provenance: an identity is never a marked text; an uncertain identity never decides a pairing; a
  global stored into by several ExCreateCallback sites never names its object as a fact; every label of a
  callback (major function, context type, object type) goes through the single label helper and a run-time
  label is marked and doubted; a name is never replaced on a stale read; a definition is followed only when
  it dominates its use.
* Bounded and cancellable: a cancel seen by the run-time store search is reported once and stops the
  decoding before the next call site; a lower-bound count reads "at least"; pass-through unwrapping is
  depth-capped; writability is checked on every page of a read.
* Graceful degradation: a failing undo commit or state store never aborts the scan, and what was not
  recorded is a warning in the report the user sees.
"""

from __future__ import annotations

import ast
import contextlib
import re
from pathlib import Path

import binaryninja as bn
import pytest

from builders import UNK, Image, c, flt_registration, guid_bytes, ld, site, wfp_callout
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory import plugin
from kernel_callback_inventory.core import inventory as inventory_module
from kernel_callback_inventory.core import pairing as pairing_module
from kernel_callback_inventory.core.inventory import RUNTIME_TEXT, UNCERTAIN_TEXT, WRITABLE_TEXT, analyze
from kernel_callback_inventory.core.memory import MAX_READ, PAGE, Memory, StoreLoss
from kernel_callback_inventory.core.model import ArgValue, CallSite, Registration, is_fact
from kernel_callback_inventory.core.report import markdown_report, plaintext_report, to_json
from test_adapter import Driver

MLIL = bn.MLIL
const, load, call = bn.const, bn.load, bn.call
PACKAGE = Path(__file__).resolve().parent.parent / "kernel_callback_inventory"
KEY = "{11111111-2222-3333-4455-66778899AABB}"


# an uncertain key never pairs as a fact


def _wfp_with_lost_key_stores():
    image = Image()
    t, r = image.text, image.rdata
    wfp_callout(image, r, key=KEY, classify=t + 0x50)
    image.put(r + 0x400, guid_bytes(KEY))

    def stores(address, length):
        if address <= r + 0x400 < address + length:
            return [StoreLoss("the code that stores into the key could not be read")]
        return []

    memory = Memory(image.read, stores=stores)
    sites = [site("FwpsCalloutRegister3", t, UNK, c(r), c(image.data_section)),
             site("FwpsCalloutUnregisterByKey0", t + 0x10, c(r + 0x400))]
    return analyze(sites, memory)


def test_an_uncertain_unregistration_key_is_bare_and_never_decides_the_pairing():
    """Blocker repro (probe p1): the key read while run-time stores were lost was ('guid', '<key> (image value; ...)'),
    so the registration read UNPAIRED with 'every unregistration found in its group undoes something else'."""
    result = _wfp_with_lost_key_stores()
    (unreg,) = result.unregistrations
    assert unreg.identity == ("guid", KEY)  # never a marked text
    assert unreg.uncertain and UNCERTAIN_TEXT in unreg.uncertain
    (reg,) = result.registrations
    assert reg.status == "undetermined" and "undoes something else" not in reg.status_reason
    assert "FwpsCalloutUnregisterByKey0" in reg.status_reason and "may differ at run time" in reg.status_reason
    assert not unreg.matched
    data = to_json(result)
    assert data["unregistrations"][0]["uncertain"] == unreg.uncertain
    assert "uncertain:" in markdown_report(result, "r")


def test_no_identity_is_ever_a_marked_text():
    """Property: whatever mark a shown text carries, the identity built from it is the bare text."""
    for mark in (UNCERTAIN_TEXT, WRITABLE_TEXT, RUNTIME_TEXT):
        bare, why = inventory_module._identity_text(f"{KEY} {mark}")
        assert bare == KEY and (why == "") == (mark == WRITABLE_TEXT)
    assert inventory_module._identity_text(KEY) == (KEY, "")
    result = _wfp_with_lost_key_stores()
    marks = (UNCERTAIN_TEXT, WRITABLE_TEXT, RUNTIME_TEXT)
    for record in result.registrations:
        for _kind, value in record.identities:
            assert not any(str(value).endswith(m) for m in marks)
    for record in result.unregistrations:
        assert record.identity is None or not any(str(record.identity[1]).endswith(m) for m in marks)


def test_a_text_never_gets_a_second_mark():
    for first in (UNCERTAIN_TEXT, WRITABLE_TEXT, RUNTIME_TEXT):
        for second in (UNCERTAIN_TEXT, WRITABLE_TEXT, RUNTIME_TEXT):
            marked = inventory_module._suffixed(inventory_module._suffixed("385100", first), second)
            assert marked == f"385100 {first}"
    assert inventory_module._suffixed("", RUNTIME_TEXT) == f'"" {RUNTIME_TEXT}'


# one global, several callback objects


def _callback_objects(names):
    image = Image()
    t, slot = image.text, image.data_section + 0x40
    sites = []
    for index, name in enumerate(names):
        attributes = image.rdata + 0x100 * index
        image.u32(attributes, 48)
        image.ptr(attributes + 16, attributes + 0x40)
        image.unicode_string(attributes + 0x40, name, attributes + 0x80)
        sites.append(site("ExCreateCallback", t + index, c(slot), c(attributes), c(0), c(1)))
    sites.append(site("ExRegisterCallback", t + 0x80, ld(slot), c(t + 0x200), UNK))
    return analyze(sites, image.memory()), slot


def test_two_callback_object_names_for_one_global_are_never_a_fact():
    """Blocker repro (probe p2): the later ExCreateCallback record replaced the earlier one silently."""
    result, slot = _callback_objects(["\\Callback\\PowerState", "\\Callback\\SetSystemTime"])
    (reg,) = result.registrations
    assert reg.details["CallbackObject"].endswith("(name not resolved)") and f"{slot:#x}" in reg.details["CallbackObject"]
    (doubt,) = [u for u in reg.unresolved if u.startswith("CallbackObject")]
    assert "'\\\\Callback\\\\PowerState'" in doubt and "'\\\\Callback\\\\SetSystemTime'" in doubt
    assert "2 ExCreateCallback sites" in doubt
    assert any(doubt in w for w in result.warnings)
    assert [r["name"] for r in result.callback_objects] == ["\\Callback\\PowerState", "\\Callback\\SetSystemTime"]


def test_one_callback_object_name_for_one_global_is_shown():
    result, _slot = _callback_objects(["\\Callback\\PowerState", "\\Callback\\PowerState"])
    (reg,) = result.registrations
    assert reg.details["CallbackObject"] == "\\Callback\\PowerState" and not reg.unresolved


def test_callback_object_names_are_resolved_once_per_global(monkeypatch):
    calls = []
    real = inventory_module._Analysis._slot_name

    def counting(self, slot, records):
        if slot not in self._slots:
            calls.append(slot)
        return real(self, slot, records)

    monkeypatch.setattr(inventory_module._Analysis, "_slot_name", counting)
    image = Image()
    t, slot = image.text, image.data_section
    sites = [site("ExCreateCallback", t + i, c(slot), UNK) for i in range(50)]
    sites += [site("ExRegisterCallback", t + 0x100 + i, ld(slot), c(t + 0x200), UNK) for i in range(50)]
    analyze(sites, image.memory())
    assert calls == [slot]  # linear: one verdict for fifty registrations that load one global


# every callback label is marked


def _flt_with_label_stores(context_store=None, major_store=None):
    image = Image()
    t, r = image.text, image.rdata
    flt_registration(image, r, operations=[(0, 0, t + 0x30, 0)],
                     contexts=[(4, 0, t + 0x70, 0x10, b"Tag1", 0, 0)])
    if context_store is not None:
        image.stores.append((r + 0x600, 2, c(context_store)))
    if major_store is not None:
        image.stores.append((r + 0x100, 1, c(major_store)))
    return analyze([site("FltRegisterFilter", t, UNK, c(r), c(image.data_section))], image.memory())


def test_a_run_time_context_type_never_labels_a_callback_as_a_fact():
    """Major repro (probe p5): the cleanup callback read detail='FLT_STREAM_CONTEXT', unresolved=[]."""
    (reg,) = _flt_with_label_stores(context_store=8).registrations
    (cleanup,) = [cb for cb in reg.callbacks if cb.role == "flt_context_cleanup"]
    assert cleanup.detail.endswith(RUNTIME_TEXT)
    (doubt,) = [u for u in reg.unresolved if u.startswith("ContextType of context entry 0")]
    assert "at run time" in doubt and "in the image" in doubt


def test_a_run_time_major_function_over_another_is_doubted():
    (reg,) = _flt_with_label_stores(major_store=3).registrations
    (pre,) = [cb for cb in reg.callbacks if cb.role == "flt_pre"]
    assert pre.detail == f"IRP_MJ_READ {RUNTIME_TEXT}"
    assert any(u.startswith("MajorFunction of operation entry 0 is set to IRP_MJ_READ at run time and holds "
                            "IRP_MJ_CREATE in the image") for u in reg.unresolved)


@pytest.mark.parametrize("field,width,offset", [("ContextType", 2, 0x600), ("MajorFunction", 1, 0x100)])
@pytest.mark.parametrize("value", [0, 1, 2, 3, 4, 8, 0x1F, ArgValue("load", 0x140005F00), UNK])
def test_every_label_stored_at_run_time_is_marked_and_doubted(field, width, offset, value):
    """Property: whatever is stored into a field that labels callbacks, every callback it labels is either
    unlabelled or labelled with a mark, and a second possible label is a doubt (never only a note)."""
    image = Image()
    t, r = image.text, image.rdata
    flt_registration(image, r, operations=[(0, 0, t + 0x30, t + 0x38)],
                     contexts=[(4, 0, t + 0x70, 0x10, b"Tag1", t + 0x78, 0)])
    image.stores.append((r + offset, width, value if isinstance(value, ArgValue) else c(value)))
    result = analyze([site("FltRegisterFilter", t, UNK, c(r), c(image.data_section))], image.memory())
    for reg in result.registrations:
        for callback in reg.callbacks:
            labelled_by = "ContextType" if callback.role.startswith("flt_context") else "MajorFunction"
            if callback.role not in ("flt_pre", "flt_post") and labelled_by != "ContextType" or labelled_by != field:
                continue  # labelled by the other field, which nobody stores into here
            label = callback.detail
            assert not label or label.endswith(RUNTIME_TEXT) or label in ("unresolved", "set at run time") or \
                not is_fact(callback), (field, value, callback)
        image_value, terminator = (0, 0x80) if width == 1 else (4, 0xFFFF)
        if isinstance(value, int) and value not in (image_value, terminator):
            assert any(u.startswith(field) and "in the image" in u for u in reg.unresolved), (field, value)


def test_every_callback_label_comes_from_the_single_label_helper():
    """Structural invariant: each ``detail`` passed to ``_add_field`` is "" or built from ``_entry_label``."""
    tree = ast.parse((PACKAGE / "core" / "inventory.py").read_text(encoding="utf-8"))
    checked = 0
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        assigned = {}
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned.setdefault(target.id, []).append(node.value)

        def labelled(expr, seen=()):
            if isinstance(expr, ast.Constant) and expr.value == "":
                return True
            if isinstance(expr, ast.Call) and getattr(expr.func, "attr", None) == "_entry_label":
                return True
            if isinstance(expr, ast.Name) and expr.id not in seen and expr.id in assigned:
                return all(labelled(value, seen + (expr.id,)) for value in assigned[expr.id])
            if isinstance(expr, ast.JoinedStr):
                parts = [v.value for v in expr.values if isinstance(v, ast.FormattedValue)]
                return bool(parts) and all(labelled(p, seen) for p in parts)
            if isinstance(expr, ast.IfExp):
                return any(isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "_entry_label"
                           for n in ast.walk(expr))
            return False

        for node in ast.walk(function):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "_add_field":
                detail = node.args[3] if len(node.args) > 3 else None
                assert detail is not None and labelled(detail), (function.name, ast.unparse(node))
                checked += 1
    assert checked >= 6


# a definition is followed only when it dominates


def _var_function(dominating):
    x = bn.Variable("x")
    fake = bn.BinaryView(b"\x00" * 16).add_fake_function(0)
    mlil = fake.set_mlil([MLIL("MLIL_SET_VAR", 1, dest=bn.Variable("y"), src=const(0)),
                          MLIL("MLIL_SET_VAR", 2, dest=x, src=const(0x140001234)),
                          call(3, 0x99, MLIL("MLIL_VAR", src=x))])
    mlil.split_blocks(1, 2)
    if not dominating:
        mlil.dominator_starts[2] = [0, 2]  # block 1 (the definition) is on one path only
    return mlil[2].params[0]


def test_a_definition_on_one_path_only_is_never_a_fact():
    """Major (static reading): a variable assigned on one path only was reported as a constant fact."""
    assert adapter.arg_value(_var_function(dominating=True)) == ArgValue("const", 0x140001234)
    assert adapter.arg_value(_var_function(dominating=False)).kind == "unknown"


def test_a_definition_after_its_use_in_one_block_is_never_followed():
    x = bn.Variable("x")
    fake = bn.BinaryView(b"\x00" * 16).add_fake_function(0)
    mlil = fake.set_mlil([call(1, 0x99, MLIL("MLIL_VAR", src=x)), MLIL("MLIL_SET_VAR", 2, dest=x, src=const(5))])
    assert adapter.arg_value(mlil[0].params[0]).kind == "unknown"


def test_a_failing_dominance_read_is_unknown_and_reported(monkeypatch):
    def broken(self):
        raise RuntimeError("no dominators")

    monkeypatch.setattr(bn.BasicBlock, "dominators", property(broken))
    losses = adapter.Losses()
    with adapter._collecting(losses):
        assert adapter.arg_value(_var_function(dominating=True)).kind == "unknown"
    assert losses.partial and any("dominates" in w for w in losses.finish())


# names are never replaced on a stale read


def test_a_name_given_after_the_scan_is_never_replaced():
    """Major (code inspection): the rename used the name read during the background scan."""
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    plan = next(p for p in result.plans if p.new_name and p.confirmed)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, plan.address, "UserNamedMeanwhile"))
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert bv.get_symbol_at(plan.address).name == "UserNamedMeanwhile"
    assert plan.address not in applied.typed_at and (plan.address, plan.new_name) not in applied.names
    assert any("was renamed to UserNamedMeanwhile after the scan" in w for w in applied.warnings)
    assert applied.renamed  # the other callbacks are still renamed


def test_an_unreadable_current_name_is_never_replaced(monkeypatch):
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    monkeypatch.setattr(adapter, "_current_name", lambda view, address: 1 / 0)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert applied.renamed == applied.typed == 0
    assert any("could not read the current name" in w for w in applied.warnings)


# a failing undo commit never loses the records


class _CommitFails:
    """A view whose undo transaction opens but raises when it is closed (committed)."""

    def __init__(self, view):
        self._view = view

    def __getattr__(self, name):
        return getattr(self._view, name)

    @contextlib.contextmanager
    def undoable_transaction(self):
        yield
        raise RuntimeError("commit failed")


def test_a_failing_undo_commit_keeps_the_records_and_the_report():
    """Major repro (probe p6): the commit's exception escaped apply_results, so nothing was recorded."""
    driver = Driver()
    view = _CommitFails(driver.bv)
    task = plugin.ScanTask(view)
    task.run()
    assert task.completed and task.applied is not None and task.applied.renamed
    assert any("committing an undo transaction failed" in w for w in task.applied.warnings)
    stored = adapter.stored_state(driver.bv)
    assert stored is not None and stored["names"]
    removed = adapter.remove_annotations(driver.bv)
    assert removed[2] == len(stored["names"])


def test_an_edit_error_inside_a_transaction_still_propagates():
    driver = Driver()

    class Both(_CommitFails):
        @contextlib.contextmanager
        def undoable_transaction(self):
            try:
                yield
            finally:
                raise RuntimeError("close failed")

    warnings = []
    with pytest.raises(ValueError):
        with adapter._undo_group(Both(driver.bv), warnings):
            raise ValueError("an edit failed")
    assert any("closing an undo transaction failed" in w for w in warnings)


# a state that is not recorded is said in the report


@pytest.mark.parametrize("stored", [{"format": adapter.METADATA_FORMAT, "version": 2}, {"format": "other"}])
def test_an_unreadable_state_means_no_edit_and_a_warning_in_the_report(stored):
    """Major repro (probe p4): 7 renames, 10 comments and 10 tags were made but not recorded."""
    driver = Driver()
    bv = driver.bv
    bv.store_metadata(adapter.METADATA_KEY, stored)
    before = list(bv.mutations)
    bn.REPORTS.clear()
    task = plugin.ScanTask(bv)
    task.run()
    assert task.applied is not None
    assert task.applied.renamed == task.applied.comments == task.applied.tags == task.applied.created == 0
    assert bv.mutations == before  # checked BEFORE editing: nothing changed that could not be recorded
    (_view, _title, markdown, plaintext) = bn.REPORTS[-1]
    assert adapter.UNREADABLE_STATE in markdown and adapter.UNREADABLE_STATE in plaintext
    assert bv.query_metadata(adapter.METADATA_KEY) == stored


def test_a_failed_store_is_a_warning_in_the_report():
    driver = Driver()

    class StoreFails:
        def __init__(self, view):
            self._view = view

        def __getattr__(self, name):
            return getattr(self._view, name)

        def store_metadata(self, key, value):
            raise RuntimeError("metadata is read-only")

    view = StoreFails(driver.bv)
    bn.REPORTS.clear()
    task = plugin.ScanTask(view)
    task.run()
    (_view, _title, markdown, _plain) = bn.REPORTS[-1]
    assert "could not be stored in the view" in markdown and "metadata is read-only" in markdown
    assert "cannot undo them" in markdown


# a cancel is reported once and stops the decoding


def test_a_cancel_seen_by_the_store_search_is_one_loss_and_stops_at_the_next_site():
    """Major repro (probe p3): decoding went on for up to 63 sites and each overlay logged a new cancel cap."""
    image = Image()
    t = image.text
    sites = []
    for index in range(40):
        r = image.rdata + 0x200 * index if index < 16 else image.data_section + 0x200 * (index - 16)
        if r + 0x200 > image.base + len(image.data):
            break
        flt_registration(image, r, operations=[(0, 0, t + 0x30, 0)], ops_address=r + 0x80, terminate=True)
        sites.append(site("FltRegisterFilter", t + index, UNK, c(r), c(image.data_section + 0x1F00)))
    state = {"calls": 0, "cancel": False}

    def stores(address, length):
        state["calls"] += 1
        if state["calls"] == 5:
            state["cancel"] = True
        if state["cancel"]:
            return [StoreLoss("the search was cancelled after 0 code references", cancelled=True)]
        return []

    memory = Memory(image.read, stores=stores)
    result = analyze(sites, memory, cancelled=lambda: state["cancel"])
    assert state["calls"] == 5  # no store is searched after the cancel
    assert len(result.registrations) <= 3  # the site in progress finishes; no further site is decoded
    cancels = [w for w in result.warnings if "cancelled" in w]
    assert len(cancels) == 2  # one store-search loss and one analysis line, never one per structure
    assert result.partial and "the inventory is partial" in result.warnings[-1]


def test_a_cancel_during_the_store_search_is_logged_once_by_the_adapter(monkeypatch):
    driver = Driver()
    state = {"calls": 0, "cancel": False}
    real_stores, real_refs = adapter.runtime_stores, adapter._code_refs

    def counting(*args, **kwargs):
        state["calls"] += 1
        if state["calls"] == 5:
            state["cancel"] = True
        return real_stores(*args, **kwargs)

    def refs(bv, address, length=None, losses=None, limit=None):
        if length is not None:  # every structure has one (empty) reference, so every search polls
            return [bn.ReferenceSource(None, None, 0)]
        return real_refs(bv, address, length, losses, limit)

    monkeypatch.setattr(adapter, "runtime_stores", counting)
    monkeypatch.setattr(adapter, "_code_refs", refs)
    bn.LOG.clear()
    result = adapter.scan(driver.bv, cancelled=lambda: state["cancel"])
    assert state["calls"] == 5
    logged = [text for level, text, _l in bn.LOG if level == "warn" and text.startswith("the search for run-time stores")]
    assert len(logged) == 1 and result.inventory.partial
    cancels = [text for level, text, _l in bn.LOG if level == "warn" and "cancelled" in text]
    assert len(cancels) <= 4  # the adapter's cap, the core's loss, the core's cancel line and the planner's: never more


# "at least N" for a lower bound


def test_a_lower_bound_of_possible_removals_says_at_least():
    first, second = ("const", 0x1000), ("const", 0x2000)
    flags = []
    for index in range(2 * pairing_module._EXACT_UNION):
        reg = Registration(site=CallSite("PsSetCreateProcessNotifyRoutine", 0x100 + index), kind="notify",
                           group="process")
        reg.remove_flag_resolved = False
        reg.identities = [first if index % 2 else second]
        flags.append(reg)
    target = Registration(site=CallSite("PsSetCreateProcessNotifyRoutine", 0x10), kind="notify", group="process")
    target.identities = [first, second]
    index = pairing_module._Index(flags + [target], [])
    first_sites, count, exact = index.possible_flag_sites("process:PsSetCreateProcessNotifyRoutine",
                                                          target.identities)
    assert not exact and len(first_sites) == pairing_module.LISTED
    pairing_module._pair_one(target, index)
    assert target.status == "undetermined" and "(at least that many)" in target.status_reason


# report escaping


def test_texts_from_the_binary_never_break_the_markdown_structure():
    image = Image()
    t = image.text
    image.put(image.rdata, b"<b>x</b>|`y`\n- injected\r\n# heading\x00")
    sites = [site("KeRegisterBugCheckCallback", t, c(image.data_section), c(t + 0x40), UNK, UNK, c(image.rdata))]
    result = analyze(sites, image.memory())
    result.registrations[0].notes.append("note\n- also injected <i>")
    result.registrations[0].unresolved.append("item\n## not a heading")
    markdown = markdown_report(result, "T")
    assert "<b>" not in markdown and "<i>" not in markdown and "&lt;b&gt;" in markdown
    lines = markdown.split("\n")
    assert not any(line.startswith(("- injected", "- also injected", "# heading", "## not a heading"))
                   for line in lines)
    assert "\\|'y'" in markdown
    plain = plaintext_report(result, "T")
    assert "<b>x</b>|`y`" in plain and not any(line.startswith("- injected") for line in plain.split("\n"))


# site comments count only facts as registered


def test_a_site_comment_never_counts_a_possible_callback_as_registered():
    image = Image()
    t, r = image.text, image.rdata
    flt_registration(image, r, callbacks={"flt_unload": t + 0x20}, operations=[(0, 0, t + 0x30, 0)])
    image.stores.append((r + 0x100 + 8, 8, c(t + 0x90)))  # the pre-operation is also written at run time
    result = analyze([site("FltRegisterFilter", t, UNK, c(r), c(image.data_section))], image.memory())
    ((_start, (text,)),) = adapter._site_comments(result).values()
    possible = sum(not is_fact(cb) for cb in result.registrations[0].callbacks)
    assert possible and f"({possible} of them only possible)" in text
    assert adapter.OWN_TAG.fullmatch(text[len(adapter.COMMENT_PREFIX) + 1:])
    assert adapter.OWN_TAG.fullmatch("FltRegisterFilter: registers 3 callbacks; pairing undetermined")  # older tags


# caps on small loops


def test_pass_through_unwrapping_is_depth_capped():
    cyclic = MLIL("MLIL_ZX", src=None)
    cyclic.src = cyclic
    assert adapter._parameter_variable(cyclic) is None  # returns, never loops forever
    deep = MLIL("MLIL_VAR", src=bn.Variable("p"))
    for _ in range(adapter.MAX_VALUE_DEPTH + 1):
        deep = MLIL("MLIL_SX", src=deep)
    assert adapter._parameter_variable(deep) is None


def test_writability_is_checked_on_every_page_of_a_read():
    start = 0x140003F00
    writable_page = 0x140005000

    def writable(address):
        return writable_page <= address < writable_page + PAGE

    memory = Memory(lambda a, n: b"\x01" * n, writable=writable)
    assert memory.ranges_writable([(start, 0x3000)]) is True  # the middle page is writable; both ends are not
    assert memory.ranges_writable([(start, 0x100)]) is False
    asked = []
    counting = Memory(lambda a, n: b"\x01" * n, writable=lambda a: asked.append(a) or False)
    assert counting.ranges_writable([(0x140001000, MAX_READ)]) is False
    assert len(asked) <= MAX_READ // PAGE + 2  # bounded per range, whatever its length


def test_readme_says_an_unreadable_state_prevents_the_edits():
    text = " ".join((PACKAGE.parent / "README.md").read_text(encoding="utf-8").split())
    assert re.search(r"no function is created, renamed or typed and no call site is annotated", text)
    assert "dominate the use" in text and "list the names" in text
    assert "warning in the report" in text
