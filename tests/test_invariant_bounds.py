"""Bounded, cancellable, "at least N": every loop over input whose size the view controls is capped and polled.

* :class:`~core.bounds.Bounded` is the single bounded iteration (its contract: ``test_core_bounds``).
* Structural invariant: every loop of the adapter and of the analysis core either runs
  through :class:`Bounded` or iterates something that is bounded by construction; the
  latter are listed below with the reason, so a new unbounded loop fails this test.
* Every cap surfaces "at least N" at warn level; the expensive passes are memoized or
  indexed and poll cancellation.
"""

from __future__ import annotations

import ast
import itertools
from pathlib import Path

import binaryninja as bn
import pytest

from builders import STACK, Image, c, ob_registration, site
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core import inventory as inventory_module
from kernel_callback_inventory.core import pairing as pairing_module
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.memory import Memory
from test_adapter import Driver

PACKAGE = Path(__file__).resolve().parent.parent / "kernel_callback_inventory"

# structural invariant

#: Loops that do not run through ``Bounded``, by (file, enclosing function, iterated expression), with the reason
#: they are bounded.  A new loop over view data must use ``Bounded`` or be reviewed and listed here.
BOUNDED_BY_CONSTRUCTION = {
    ("bn_adapter.py", "finish", "sorted(self._failures.items())"): "one entry per kind of failed read",
    ("bn_adapter.py", "_first_name", "attributes"): "a constant tuple of attribute names",
    ("bn_adapter.py", "_target_of", "{_symbol_name(symbol), str(getattr(symbol, 'name', '') or '')}"): "two names",
    ("bn_adapter.py", "_forwards_parameters", "enumerate(params)"): "the arguments of one call",
    ("bn_adapter.py", "_is_thunk", "function.mlil.instructions"): "stops after _THUNK_INSTRUCTIONS + 1",
    ("bn_adapter.py", "_calls_in", "children"): "the operands of one expression (depth <= 64)",
    ("bn_adapter.py", "_calls_in", "child if isinstance(child, (list, tuple)) else (child,)"): "one operand",
    ("bn_adapter.py", "_result_slot", "range(index + 1, min(end, index + 1 + RESULT_STORE_WINDOW))"):
        "RESULT_STORE_WINDOW instructions",
    ("bn_adapter.py", "_mlil_at", "list(many)"): "the MLIL of one LLIL instruction",
    ("bn_adapter.py", "_collect", "_mlil_at(function, ref_address, result)"): "the MLIL of one reference",
    ("bn_adapter.py", "_collect", "_calls_in(instruction, losses=result)"): "the calls in one instruction",
    ("bn_adapter.py", "_collect", "calls"): "the calls at one reference",
    ("bn_adapter.py", "_collect", "sorted(targets.items())"): "the table APIs found (bounded by MAX_SYMBOLS)",
    ("bn_adapter.py", "runtime_stores", "_mlil_at(function, ref_address, tally)"): "the MLIL of one reference",
    ("bn_adapter.py", "_pointer_size", "(lambda: bv, lambda: getattr(bv, 'arch', None))"): "two reads",
    ("bn_adapter.py", "_analyze_collected", "inventory.warnings"): "the core's warnings (bounded by its caps)",
    ("bn_adapter.py", "_apply_type", "(True, False)"): "two prototype attempts",
    ("bn_adapter.py", "_site_comments", "inventory.registrations"): "the analysed sites (core MAX_SITES)",
    ("bn_adapter.py", "_site_comments", "inventory.unregistrations"): "the analysed sites (core MAX_SITES)",
    ("bn_adapter.py", "comment", "existing.split('\\n')"): "the lines of one comment",
    ("bn_adapter.py", "strip_comment", "text.split('\\n')"): "the lines of one comment",
    ("bn_adapter.py", "tag", "lines"): "the lines of one site",
    ("bn_adapter.py", "add", "params"): "the arguments of one call",
    ("bn_adapter.py", "remove_annotations", "sites"): "the recorded and commented sites, sorted once",
    ("bn_adapter.py", "remove_annotations", "_list(state.get('comment_sites'))"):
        "the stored state (bounded by what earlier applies recorded under MAX_APPLY)",
    ("bn_adapter.py", "remove_annotations", "dict(getattr(bv, 'address_comments', {}) or {}).items()"):
        "one linear pass over the view's comments, inside the guard",
    ("bn_adapter.py", "_clear_comment", "[bv] + (owners if owners is not _FAILED else [])"):
        "the functions that contain one address",
    ("bn_adapter.py", "store_state", "applied.tag_sites"): "what this apply recorded (MAX_APPLY)",
    ("bn_adapter.py", "store_state", "applied.names"): "what this apply recorded (MAX_APPLY)",
    ("bn_adapter.py", "_unique", "dict.fromkeys((tuple(p) for p in pairs))"): "one linear pass",
    ("bn_adapter.py", "_unique", "pairs"): "one linear pass",
    ("bn_adapter.py", "_list", "value or []"): "one linear pass over a stored list",
    ("bn_adapter.py", "_pairs", "value if isinstance(value, list) else []"): "one linear pass over a stored list",
    ("bn_adapter.py", "_given_names", "_pairs(state.get('names'), named=True)"): "one linear pass over the stored "
                                                                               "names list (see _pairs)",
    ("inventory.py", "_memory_lost", "fresh"): "the losses since the last call",
    ("inventory.py", "_decode", "lost"): "the losses of one decode",
    ("inventory.py", "_decode", "getattr(decoded, 'losses', ())"): "the losses of one decode",
    ("inventory.py", "_provenance", "states"): "the structures of one registration",
    ("inventory.py", "_provenance", "dict.fromkeys((a for a in addresses if a))"): "at most three addresses",
    ("inventory.py", "_provenance", "addresses"): "at most three addresses",
    ("inventory.py", "_provenance", "reg.callbacks[first:]"): "the callbacks of one decode",
    ("inventory.py", "_add_field", "value.candidates"): "the stores into one field (MAX_STORES)",
    ("inventory.py", "_add_field", "listed"): "the stores into one field (MAX_STORES)",
    ("inventory.py", "_add_field", "unresolved"): "the stores into one field (MAX_STORES)",
    ("inventory.py", "register", "spec.extra"): "a constant table entry",
    ("inventory.py", "_ob", "decoded.operations"): "MAX_OB_OPERATIONS",
    ("inventory.py", "_flt", "decoded.callbacks.items()"): "the FLT_REGISTRATION callback fields",
    ("inventory.py", "_flt", "decoded.operations"): "MAX_FLT_OPERATIONS",
    ("inventory.py", "_flt", "decoded.contexts"): "MAX_FLT_CONTEXTS",
    ("inventory.py", "callback_objects", "strings"): "one linear pass to index the strings",
    ("inventory.py", "_guess", "dict.fromkeys(addresses)"): "the strings of one function, read once each",
    ("inventory.py", "analyze", "sites"): "one O(1) pass per site without image reads (counted for 'at least N')",
    ("inventory.py", "analyze", "accepted"): "one linear pass over the accepted sites (MAX_SITES)",
    ("inventory.py", "analyze", "strings"): "one linear pass over the accepted sites (MAX_SITES)",
    ("inventory.py", "_add_field", "value.widths"): "the widths of one field",
    ("pairing.py", "__init__", "enumerate(unregistrations)"): "one linear pass to build the index",
    ("pairing.py", "__init__", "enumerate(registrations)"): "one linear pass to build the index",
    ("pairing.py", "__init__", "dict.fromkeys(registration.identities)"): "the identities of one registration",
    ("pairing.py", "matches", "identities"): "the identities of one registration",
    ("pairing.py", "possible_flag_sites", "identities"): "the identities of one registration",
    ("pairing.py", "possible_flag_sites", "every[:LISTED]"): "LISTED",
    ("pairing.py", "possible_flag_sites", "lists"): "the identities of one registration",
    ("pairing.py", "possible_flag_sites", "entries"): "the matches it reports",
    ("pairing.py", "possible_flag_sites", "first"): "LISTED",
    ("pairing.py", "foreign", "self.by_kind.get(group, {}).items()"): "computed once per (scope, kinds)",
    ("pairing.py", "foreign", "items"): "computed once per (scope, kinds)",
    ("pairing.py", "pair", "registrations[loop.count:]"): "the rest after a cancel, marked once",
    ("pairing.py", "_pair_one", "matched"): "the matches it reports",
    ("pairing.py", "_pair_one", "matched[:LISTED]"): "LISTED",
    ("pairing.py", "_pair_one", "open_unregistrations[:LISTED]"): "LISTED",
    ("pairing.py", "_pair_one", "flag_sites"): "LISTED",
    ("pairing.py", "_pair_one", "identities"): "the identities of one registration",
    ("pairing.py", "_pair_one", "foreign[:LISTED]"): "LISTED",
    ("pairing.py", "_variant_suffix", "registration.notes"): "the notes of one registration",
    ("pairing.py", "_note_other_variants", "identities"): "the identities of one registration",
    ("pairing.py", "_note_other_variants", "index.any_variant.get((registration.group, identity), ())"):
        "the matches it reports",
    ("bn_adapter.py", "_analyze_collected", "planning"): "the cap and cancel messages of plan_functions (at most two)",
    ("inventory.py", "_flt", "(('flt_context_cleanup', ctx.cleanup), ('flt_context_allocate', ctx.allocate), "
                             "('flt_context_free', ctx.free))"): "the three callback fields of one context",
    ("inventory.py", "_wfp", "((f'wfp_classify{version}', decoded.classify), (f'wfp_notify{version}', decoded.notify), "
                             "('wfp_flow_delete', decoded.flow_delete))"): "the three callback fields of one callout",
    ("naming.py", "_camel", "major_name[len('IRP_MJ_'):].split('_')"): "the words of one IRP major function name",
    ("naming.py", "_own_stems", "ROLES.values()"): "the constant role table",
    ("naming.py", "_prototype_key", "role(role_name).params"): "the parameters of one prototype",
    ("naming.py", "plan_functions", "entries"): "the uses of one function (the analysed callbacks, polled above)",
    ("naming.py", "plan_functions", "roles"): "the roles of one function",
    ("naming.py", "_choose_stem", "roles"): "the roles of one function",
    ("memory.py", "trace", "self._traces"): "the open traces (nested at most a few deep)",
    ("memory.py", "read", "self._traces"): "the open traces (nested at most a few deep)",
    ("memory.py", "ranges_writable", "dict.fromkeys((a for a in addresses if a > 0))"):
        "the reads of one decode (READ_BUDGET), memoized",
    ("memory.py", "ranges_writable", "addresses"): "two addresses per read of one decode (READ_BUDGET)",
    ("memory.py", "ranges_writable", "ranges"): "the reads of one decode (READ_BUDGET)",
    ("memory.py", "set_string_inits", "inits"): "the RtlInitUnicodeString sites, through the analysis loop",
    ("memory.py", "_fetch", "taken"): "MAX_STORES + 1 + MAX_STORE_LOSSES (islice)",
    ("memory.py", "overlay", "before or ()"): "MAX_STORES + 1 + MAX_STORE_LOSSES (islice)",
    ("memory.py", "overlay", "entries or ()"): "MAX_STORES + 1 + MAX_STORE_LOSSES (islice)",
    ("memory.py", "field", "range(start - MAX_STORE_WIDTH + 1, end)"): "MAX_STORE_WIDTH + the field width",
    ("memory.py", "field", "overlay.get(where, ())"): "the stores at one address (MAX_STORES)",
    ("memory.py", "field", "exact"): "the stores into one field (MAX_STORES)",
    ("memory.py", "field", "stores"): "the stores into one field (MAX_STORES)",
    ("memory.py", "_compose", "stores"): "the stores into one field (MAX_STORES)",
    ("memory.py", "_compose", "enumerate(encoded)"): "the bytes of one store (MAX_STORE_WIDTH)",
    ("inventory.py", "doubt", "messages"): "the uncertain values of one decode (at most a few per structure)",
    ("pairing.py", "_first_and_total", "lists"): "the lists of one registration's identities (at most three)",
    ("pairing.py", "_first_and_total", "heapq.merge(*lists, key=key)"):
        "stops after `limit` distinct items (MAX_PAIRED_LISTED or LISTED)",
    ("pairing.py", "_first_and_total", "items"): "only when all lists hold at most _EXACT_UNION entries",
    ("pairing.py", "matches", "key[1]"): "the identities of one registration",
    ("pairing.py", "matches", "items"): "each (scope, identity) list is marked once (self._marked)",
    ("pairing.py", "_flag_sites", "every[:LISTED]"): "LISTED",
    ("pairing.py", "_flag_sites", "identities"): "the identities of one registration",
    ("pairing.py", "_flag_sites", "first"): "LISTED",
    ("pairing.py", "other_variants", "identities"): "the identities of one registration",
    ("pairing.py", "other_variants", "self.any_variant.get((group, identity), ())"):
        "computed once per (group, identity), memoized",
    ("pairing.py", "_pair_one", "missing"): "the alternative identities of one registration (two)",
    ("pairing.py", "_unmatched_alternatives", "identities"): "the identities of one registration",
    ("pairing.py", "_unmatched_alternatives", "alternatives"): "the alternative identities of one registration (two)",
    ("naming.py", "plan_functions", "confirmed[address]"): "the confirmed uses of one function",
    ("bn_adapter.py", "_remove_own_tags", "tags"): "the tags at one address",
    ("bn_adapter.py", "_remove_own_tags", "typed"): "the tags at one address",
    ("bn_adapter.py", "_remove_own_tags", "own"): "the tags at one address",
    ("bn_adapter.py", "_report_jumps", "unique[:4]"): "four listed jumps",
    ("bn_adapter.py", "_record_outcomes", "plans"):
        "the plans of one scan (plan_functions makes at most MAX_FUNCTIONS); O(1) set lookups each, no view access",
    ("bn_adapter.py", "_dominates", "dominators"): "itertools.islice: at most MAX_DOMINATORS blocks",
    ("bn_adapter.py", "_site_comments", "reg.callbacks"): "the callbacks of one registration (decoder caps)",
    ("inventory.py", "_slot_name", "records"):
        "the ExCreateCallback sites of one global (MAX_SITES), computed once per global (memoized)",
    ("inventory.py", "_slot_name", "records[:_NAMES_LISTED]"): "_NAMES_LISTED records",
    ("inventory.py", "_slot_name", "record.get('notes') or ()"): "the notes of one record",
    ("inventory.py", "_slot_name", "names[:_NAMES_LISTED]"): "_NAMES_LISTED names",
    ("inventory.py", "_suffixed", "_MARKS"): "a constant tuple of three marks",
    ("inventory.py", "_identity_text", "_MARKS"): "a constant tuple of three marks",
    ("inventory.py", "_wfp", "(decoded.key, decoded.image_key if decoded.key else None)"): "two keys",
    ("inventory.py", "_wfp", "keys"): "at most two keys",
    ("pairing.py", "of_kinds", "key[1]"): "the identity kinds of one registration (three kinds exist)",
    ("pairing.py", "of_kinds", "self.by_kind.get(group, {}).get(kind, ())"): "computed once per (scope, kinds)",
    ("pairing.py", "_pair_one", "doubtful"): "the identities of one registration",
    ("pairing.py", "_pair_one", "doubted[:LISTED]"): "LISTED",
    ("pairing.py", "_doubted_kinds", "doubtful"): "the identities of one registration",
    ("bn_adapter.py", "finish", "sorted(self._caps.items())"): "one entry per kind of cap",
    ("bn_adapter.py", "_dominates", "enumerate(dominators)"): "itertools.islice: at most MAX_DOMINATORS + 1 blocks",
    ("pairing.py", "mark", "identities"): "the identities of one registration",
    ("pairing.py", "mark", "self.by_identity.get((group, identity), ())"):
        "each (scope, identity, certainty) list is marked once (self._marked)",
    ("pairing.py", "_mark_matches", "identities"): "the identities of one registration",
    ("memory.py", "viable", "values[1:]"): "the image value of one field (at most one)",
}
FILES = ("bn_adapter.py", "core/inventory.py", "core/pairing.py", "core/naming.py", "core/memory.py")


def _loops():
    """(file, enclosing function, iterated expression, whether it is a Bounded) for every loop and comprehension."""
    found = []
    for name in FILES:
        tree = ast.parse((PACKAGE / name).read_text(encoding="utf-8"))
        bounded_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and \
                    getattr(node.value.func, "id", None) in ("Bounded", "_remove_loop"):
                bounded_names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and \
                    getattr(node.value.func, "attr", None) == "loop":
                bounded_names |= {t.id for t in node.targets if isinstance(t, ast.Name)}

        def visit(node, function):
            for child in ast.iter_child_nodes(node):
                scope = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
                if isinstance(child, (ast.For, ast.comprehension)):
                    source = ast.unparse(child.iter)
                    bounded = (isinstance(child.iter, ast.Name) and child.iter.id in bounded_names) or (
                        isinstance(child.iter, ast.Call) and (getattr(child.iter.func, "id", None) == "Bounded" or
                                                              getattr(child.iter.func, "attr", None) == "loop"))
                    found.append((Path(name).name, function, source, bounded))
                visit(child, scope)

        visit(tree, "<module>")
    return found


def _key(file, function, source):
    """A table key that does not depend on how this Python version's ``ast.unparse`` spaces the source."""
    return file, function, source.replace(" ", "")


def test_every_loop_is_bounded_or_reviewed():
    loops = _loops()
    reviewed = {_key(*key) for key in BOUNDED_BY_CONSTRUCTION}
    unreviewed = [(f, fn, src) for f, fn, src, bounded in loops if not bounded and _key(f, fn, src) not in reviewed]
    assert not unreviewed, unreviewed
    assert sum(bounded for *_rest, bounded in loops) >= 10  # the scans themselves run through Bounded
    while_loops = [node for name in FILES for node in ast.walk(ast.parse((PACKAGE / name).read_text(encoding="utf-8")))
                   if isinstance(node, ast.While)]
    # Two reviewed while loops: following pass-through operators (bounded by the expression depth) and the thunk
    # work queue (each thunk is queued once: visited_thunks, depth MAX_THUNK_DEPTH).
    assert len(while_loops) == 2


# every cap says "at least N"


def test_every_adapter_cap_surfaces_at_least_n(monkeypatch):
    driver = Driver()
    monkeypatch.setattr(adapter, "MAX_SYMBOLS", 2)
    warnings = []
    adapter.find_api_targets(driver.bv, warnings)
    assert any("at least 3 symbols exist" in w for w in warnings)
    monkeypatch.setattr(adapter, "MAX_SYMBOLS", 2_000_000)
    monkeypatch.setattr(adapter, "MAX_REFS", 2)
    bn.LOG.clear()
    collected = adapter.collect_sites(driver.bv)
    assert collected.partial and any("at least 3 references" in w for w in collected.warnings)
    assert any(level == "warn" and "at least 3 references" in text for level, text, _l in bn.LOG)


def test_apply_and_remove_caps_surface_at_least_n(monkeypatch):
    driver = Driver()
    bv = driver.bv
    result = adapter.scan(bv)
    monkeypatch.setattr(adapter, "MAX_APPLY", 1)
    bn.LOG.clear()
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert any(f"at least {len(result.plans) - 1} callback functions" in w for w in applied.warnings)
    assert any("call sites were annotated" in w and "at least" in w for w in applied.warnings)
    assert any(level == "warn" and "at least" in text for level, text, _l in bn.LOG)
    monkeypatch.setattr(adapter, "MAX_APPLY", 100_000)
    adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
    recorded = adapter.stored_state(bv)
    monkeypatch.setattr(adapter, "MAX_APPLY", 1)
    problems = []
    adapter.remove_annotations(bv, problems=problems)
    for noun in ("comment sites", "tag sites", "names"):
        assert any(f"recorded {noun} were processed" in p and "are kept for a later run" in p and "at least" in p
                   for p in problems), noun
    state = adapter.stored_state(bv)  # what the cap skipped stays recorded for a later run
    assert len(state["comment_sites"]) == len(recorded["comment_sites"]) - 1
    assert len(state["tag_sites"]) == len(recorded["tag_sites"]) - 1 and len(state["names"]) == len(recorded["names"]) - 1


def test_core_site_cap_surfaces_at_least_n(monkeypatch):
    monkeypatch.setattr(inventory_module, "MAX_SITES", 2)
    many = [site("PsSetLoadImageNotifyRoutine", 0x10 + i, c(0x1000 + i)) for i in range(5)]
    result = analyze(many)
    assert result.partial and "at least 5 call sites" in result.warnings[0]


# memoized, indexed and polled


def test_thunk_detection_is_memoized_per_function(monkeypatch):
    driver = Driver()
    calls = []
    real = adapter._is_thunk
    monkeypatch.setattr(adapter, "_is_thunk", lambda function, call=None: calls.append(1) or real(function, call))
    collector = adapter._Collector()
    function = driver.bv.get_function_at(driver.thunk)
    call = list(function.mlil.instructions)[0]
    assert collector.is_thunk(function, call) == collector.is_thunk(function, call)
    assert len(calls) == 1


def test_run_time_stores_are_read_once_per_structure():
    image = Image()
    t, reg = image.text, image.data_section
    ob_registration(image, reg, operations=[(0, 1, t + 0x10, 0)])
    asked = []

    def stores(address, length):
        asked.append((address, length))
        return []

    memory = Memory(image.read, stores=stores)
    sites = [site("ObRegisterCallbacks", t + i, c(reg), c(reg + 0x900 + 8 * i)) for i in range(20)]
    analyze(sites, memory)
    assert len(asked) == len(set(asked))  # every span is asked for once, whatever the number of sites


def test_writability_is_memoized():
    asked = []
    memory = Memory(lambda a, n: b"\x00" * n, writable=lambda a: asked.append(a) or False)
    assert memory.writable_at(0x10) is False and memory.writable_at(0x10) is False and asked == [0x10]


def test_pairing_indexes_foreign_identities_once(monkeypatch):
    many = [site("PsSetLoadImageNotifyRoutine", 0x10 + i, c(0x1000 + i)) for i in range(50)]
    many.append(site("PsRemoveLoadImageNotifyRoutine", 0x900, bn and __import__("builders").ld(0x5000)))
    computed = []
    real = pairing_module._Index.foreign

    def counting(self, group, kinds):
        kinds = tuple(kinds)
        key = (group, tuple(sorted(set(kinds))))
        if key not in self._foreign:
            computed.append(key)
        return real(self, group, kinds)

    monkeypatch.setattr(pairing_module._Index, "foreign", counting)
    result = analyze(many)
    assert all(r.status == "undetermined" for r in result.registrations)
    assert len(computed) == 1


def test_run_time_store_search_polls_cancellation(monkeypatch):
    driver = Driver()

    def endless(*args, **kwargs):
        for index in itertools.count():
            yield bn.ReferenceSource(None, None, index)

    monkeypatch.setattr(bn.BinaryView, "get_code_refs", endless)
    monkeypatch.setattr(adapter, "PROGRESS_EVERY", 4)
    polls = []
    losses = adapter.Losses()
    found = adapter.runtime_stores(driver.bv, driver.ob, 0x40, losses, cancelled=lambda: polls.append(1) or True)
    assert polls == [1] and losses.partial
    assert isinstance(found[0], adapter.StoreLoss) and "was cancelled after 0 code references" in found[0].message


# planning the callback functions


def _many_callbacks(count):
    return analyze([site("PsSetLoadImageNotifyRoutine", 0x10 + i, c(0x1000 + i)) for i in range(count)])


def test_planning_is_capped_with_at_least_n(monkeypatch):
    from kernel_callback_inventory.core import naming

    monkeypatch.setattr(naming, "MAX_FUNCTIONS", 3)
    asked, problems = [], []
    plans = naming.plan_functions(_many_callbacks(5), lambda a: asked.append(a), problems=problems)
    assert len(plans) == 3 and len(asked) == 3  # no name is read beyond the cap
    assert problems == ["at least 5 callback functions were found; only the first 3 were planned (named and typed)"]
    assert len(naming.plan_functions(_many_callbacks(5), lambda a: None)) == 3  # without a problems list too


def test_planning_polls_cancellation_and_reads_no_name_after_a_cancel():
    from kernel_callback_inventory.core import naming

    inventory = _many_callbacks(200)
    asked, problems = [], []
    assert naming.plan_functions(inventory, asked.append, cancelled=lambda: True, problems=problems) == []
    assert not asked and "was cancelled after 0 callbacks" in problems[0]
    polls = []

    def late():  # cancels at the second poll of the function loop (after the callback pass polled 4 times)
        polls.append(1)
        return len(polls) > 5

    problems = []
    plans = naming.plan_functions(inventory, asked.append, cancelled=late, problems=problems)
    assert len(plans) == len(asked) == 64 and polls  # polled every 64 functions
    assert problems == ["planning the callback functions was cancelled; at least 136 callback functions were not "
                        "planned"]


def test_a_cancelled_scan_reads_no_function_name(monkeypatch):
    driver = Driver()
    names = []
    real = adapter._current_name
    monkeypatch.setattr(adapter, "_current_name", lambda bv, address: names.append(address) or real(bv, address))
    calls = []

    def cancel_after_collect():
        calls.append(1)
        return any(level == "info" and "Decoding" in text for level, text, _l in bn.LOG) or len(calls) > 10_000

    bn.LOG.clear()
    result = adapter.scan(driver.bv, progress=lambda text: bn.LOG.append(("info", text, None)),
                          cancelled=cancel_after_collect)
    assert not names and not result.plans and result.inventory.partial
    assert any(level == "warn" and "cancelled" in text for level, text, _l in bn.LOG)


def test_callback_object_loops_poll_cancellation():
    image = Image()
    t = image.text
    strings = [site("RtlInitUnicodeString", t + i, STACK, c(image.rdata + 0x40 * i), start=0x2000) for i in range(100)]
    creates = [site("ExCreateCallback", t + 0x200, c(image.data_section), STACK, start=0x2000)]
    for i in range(100):
        image.utf16z(image.rdata + 0x40 * i, f"\\Callback\\N{i}")
    polls = []
    result = analyze(strings + creates, image.memory(), cancelled=lambda: polls.append(1) or len(polls) > 1)
    assert result.partial and len(polls) == 2 and not result.registrations
    assert "the inventory is partial" in result.warnings[-1]
    reads = []
    memory = Memory(lambda a, n: reads.append(a) or image.read(a, n))
    analysis = inventory_module._Analysis(memory, None, cancelled=lambda: True)
    assert analysis._guess([image.rdata + 0x40 * i for i in range(100)], creates[0]) is None and not reads
