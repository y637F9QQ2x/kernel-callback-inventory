"""Full-sweep round 5: each finding as a regression test, plus the invariants that keep its class from recurring.

* Fact provenance: an unresolved FLT ``Version`` decodes the fields of every layout up to the latest (never only
  the image's); an unregistration is "matched" only when it certainly undoes a ``paired`` registration (the single
  :func:`match_state` renders every other match as possible); an image value under which the call cannot succeed
  (an OB count of 0, a NULL array, a non-2.x FLT version) is dropped through the single :func:`viable` helper, never
  made an alternative; a Ps* routine whose Remove flag is not a constant is only a possible callback; the decoded
  OB RegistrationContext and FLT Size are shown.
* Bounded: every per-element cap in value resolution (the call-search depth, the dominator cap) reaches the
  report as "at least N" through the single :func:`bn_adapter._capped` sink.
* Annotation hygiene: a stale view-level ``[kcb]`` line is removed when the site's function now exists.
"""

from __future__ import annotations

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import binaryninja as bn
import pytest

from builders import UNK, Image, c, flt_registration, guid_bytes, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core.flt_decode import FLT_CALLBACK_FIELDS, decode_flt_registration
from kernel_callback_inventory.core.inventory import CONDITIONAL_KEY, analyze
from kernel_callback_inventory.core.errors import ParseError
from kernel_callback_inventory.core.memory import Memory, StoreLoss, viable
from kernel_callback_inventory.core.model import (MATCH_STATES, CallSite, Field, Registration, Unregistration,
                                                  is_fact, match_state)
from kernel_callback_inventory.core.naming import plan_functions
from kernel_callback_inventory.core.ob_decode import decode_ob_registration
from kernel_callback_inventory.core.pairing import pair
from kernel_callback_inventory.core.report import markdown_report, plaintext_report, to_json

PACKAGE = Path(__file__).resolve().parent.parent / "kernel_callback_inventory"
KEY = "{11111111-2222-3333-4455-66778899AABB}"
LATER = [role for role, _name, _a, _b, since in FLT_CALLBACK_FIELDS if since > 0x0200]


# blocker: an unresolved FLT Version


def _flt_unresolved_version(image_version):
    image = Image()
    t, a = image.text, image.data_section
    flt_registration(image, a, version=image_version, callbacks={"flt_unload": t + 0x10}, terminate=False,
                     ops_address=0)
    image.ptr(a + 88, t + 0x20)  # TransactionNotificationCallback (0x0201 and later)
    image.ptr(a + 104, t + 0x30)  # SectionNotificationCallback (0x0202 and later)
    image.stores.append((a + 2, 2, ld(image.data_section + 0x800)))
    return image, a


def test_an_unresolved_version_never_drops_the_fields_of_later_layouts():
    """Blocker repro: image 0x0200, Version stored from a global; the later callbacks were silently dropped."""
    image, a = _flt_unresolved_version(0x0200)
    t = image.text
    decoded = decode_flt_registration(image.memory(), a)
    assert {"flt_unload", "flt_transaction_notification", "flt_section_notification"} <= set(decoded.callbacks)
    assert set(decoded.callback_conditions) >= {"flt_transaction_notification", "flt_section_notification"}
    assert "flt_unload" not in decoded.callback_conditions
    note = next(n for n in decoded.notes if n.startswith("Version is stored at run time"))
    assert "the fields up to the 0x0203 layout" in note and "listed as conditional" in note
    result = analyze([site("FltRegisterFilter", t, UNK, c(a), c(image.data_section + 0x900))],
                     image.memory(writable=lambda _a: False))
    (reg,) = result.registrations
    found = {cb.role: cb for cb in reg.callbacks}
    assert is_fact(found["flt_unload"])
    for role in ("flt_transaction_notification", "flt_section_notification"):
        assert not is_fact(found[role]) and "Version is also set at run time" in found[role].uncertain
    plans = {p.address: p for p in plan_functions(result, lambda _a: None)}
    assert plans[t + 0x10].confirmed and not plans[t + 0x20].confirmed and not plans[t + 0x30].confirmed


@pytest.mark.parametrize("image_version", [0x0200, 0x0201, 0x0202, 0x0203, 0x0101])
def test_every_callback_field_of_every_layout_is_listed_when_the_version_is_unresolved(image_version):
    """Property: whatever the image holds, an unresolved Version lists every non-NULL callback field of every layout,
    and exactly the fields after 0x0200 are conditional."""
    image = Image()
    t, a = image.text, image.rdata
    callbacks = {role: t + 0x10 * (i + 1) for i, (role, *_rest) in enumerate(FLT_CALLBACK_FIELDS)}
    flt_registration(image, a, version=image_version, callbacks=callbacks, terminate=False, ops_address=0)
    image.stores.append((a + 2, 2, UNK))
    decoded = decode_flt_registration(image.memory(), a)
    assert set(decoded.callbacks) == set(callbacks)
    assert set(decoded.callback_conditions) == set(LATER)


def test_a_later_layout_past_the_readable_image_costs_only_its_fields():
    image = Image(size=0x5000 + 96)  # the FLT_REGISTRATION ends 8 bytes after the 0x0200 layout
    t, a = image.text, image.base + 0x5000
    flt_registration(image, a, version=0x0200, callbacks={"flt_unload": t + 0x10}, terminate=False, ops_address=0)
    image.stores.append((a + 2, 2, UNK))
    decoded = decode_flt_registration(image.memory(), a)
    assert "flt_unload" in decoded.callbacks and not set(decoded.callbacks) & set(LATER)
    assert any("only 88 bytes of the FLT_REGISTRATION are readable" in loss and "later versions add are unknown" in loss
               for loss in decoded.losses)
    image = Image(size=0x5000 + 40)  # not even the 0x0200 layout is readable: the read error stands
    image.u16(image.base + 0x5000, 88)
    image.u16(image.base + 0x5002, 0x0200)
    image.stores.append((image.base + 0x5002, 2, UNK))
    with pytest.raises(ParseError):
        decode_flt_registration(image.memory(), image.base + 0x5000)


# major: a match is a fact only if certain


def _wfp_alternative_keys():
    """Repro A: the callout key K1 in the image, two 8-byte constant stores writing K2; an unregistration names K1."""
    image = Image()
    t, callout = image.text, image.data_section
    wfp_callout(image, callout, key=KEY, classify=t + 0x50)
    image.stores += [(callout, 8, c(1)), (callout + 8, 8, c(2))]
    image.put(image.rdata + 0x300, guid_bytes(KEY))
    sites = [site("FwpsCalloutRegister3", t, UNK, c(callout), UNK),
             site("FwpsCalloutUnregisterByKey0", t + 0x10, c(image.rdata + 0x300))]
    return analyze(sites, image.memory())


def _wfp_lost_key_stores():
    """Repro B: the stores callback yields a StoreLoss for the callout; an unregistration names its image key."""
    image = Image()
    t, callout = image.text, image.data_section
    wfp_callout(image, callout, key=KEY, classify=t + 0x50)
    image.put(image.rdata + 0x300, guid_bytes(KEY))

    def stores(address, length):
        if address <= callout < address + length:
            return [StoreLoss("the code that stores into the callout could not be read")]
        return []

    sites = [site("FwpsCalloutRegister3", t, UNK, c(callout), UNK),
             site("FwpsCalloutUnregisterByKey0", t + 0x10, c(image.rdata + 0x300))]
    return analyze(sites, Memory(image.read, stores=stores, writable=lambda _a: False))


@pytest.mark.parametrize("build", [_wfp_alternative_keys, _wfp_lost_key_stores])
def test_an_unregistration_is_never_matched_through_an_undetermined_registration(build):
    result = build()
    (reg,) = result.registrations
    (unreg,) = result.unregistrations
    assert reg.status == "undetermined"
    assert not unreg.matched and unreg.possible_match and match_state(unreg) == "possible"
    data = to_json(result)["unregistrations"][0]
    assert data["matched"] is False and data["match"] == "possible"
    assert "possibly (the registration it names is undetermined)" in markdown_report(result, "r")
    assert "possibly" in plaintext_report(result, "r")
    ((_start, lines),) = [entry for address, entry in adapter._site_comments(result).items()
                          if address == unreg.site.address]
    assert lines == ["[kcb] FwpsCalloutUnregisterByKey0: unregisters (wfp); may match a registration (undetermined)"]
    assert adapter.OWN_TAG.fullmatch(lines[0][len("[kcb] "):])


def test_a_certain_identity_still_matches_and_a_paired_alternative_only_possibly():
    image = Image()
    t, callout = image.text, image.data_section
    wfp_callout(image, callout, key=KEY, classify=t + 0x50)
    image.stores += [(callout, 8, c(1)), (callout + 8, 8, c(2))]
    image.put(image.rdata + 0x300, guid_bytes(KEY))
    slot = image.data_section + 0x40
    sites = [site("FwpsCalloutRegister3", t, UNK, c(callout), c(slot)),
             site("FwpsCalloutUnregisterById0", t + 0x10, ld(slot)),
             site("FwpsCalloutUnregisterByKey0", t + 0x20, c(image.rdata + 0x300))]
    result = analyze(sites, image.memory())
    (reg,) = result.registrations
    by_id, by_key = result.unregistrations
    assert reg.status == "paired"
    assert match_state(by_id) == "yes" and match_state(by_key) == "possible"


def _unreg(api, address, identity, group="image"):
    return Unregistration(CallSite(api, address), group, identity)


def test_matched_holds_exactly_for_unregistrations_of_paired_certain_identities():
    """Property over every combination of a registration's identity shape: an unregistration is matched exactly when a
    paired registration names its identity as a certain (not alternative, not doubtful) identity."""
    ident_a, ident_b = ("guid", "{A}"), ("guid", "{B}")
    shapes = {"plain": ([ident_a], [], []), "alternatives": ([ident_a, ident_b], [ident_a, ident_b], []),
              "doubtful": ([ident_a], [], [ident_a]), "slot+alternative": ([("load", 0x40), ident_a], [ident_a], [])}
    for name, (identities, alternatives, doubtful) in shapes.items():
        for named in itertools.product([None, ident_a, ident_b, ("load", 0x40)], repeat=2):
            reg = Registration(CallSite("FwpsCalloutRegister3", 1), "wfp", "wfp", identities=list(identities),
                               identity_alternatives=list(alternatives), uncertain_identities=list(doubtful))
            unregs = [Unregistration(CallSite("FwpsCalloutUnregisterByKey0", 0x10 + i), "wfp", identity)
                      for i, identity in enumerate(named) if identity is not None]
            pair([reg], unregs)
            certain = [i for i in identities if i not in alternatives and i not in doubtful]
            for unreg in unregs:
                expected = reg.status == "paired" and unreg.identity in certain
                assert unreg.matched == expected, (name, named, reg.status, unreg)
                if unreg.identity in identities and not expected:
                    assert match_state(unreg) == "possible", (name, named)
                assert match_state(unreg) in MATCH_STATES


def test_matched_is_never_set_outside_the_single_mark():
    """Structural: ``.matched`` / ``.possible_match`` are assigned only in ``_Index.mark``."""
    assigned = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef):
                for inner in ast.walk(node):
                    if isinstance(inner, (ast.Assign, ast.AugAssign)):
                        targets = inner.targets if isinstance(inner, ast.Assign) else [inner.target]
                        for target in targets:
                            if isinstance(target, ast.Attribute) and target.attr in ("matched", "possible_match"):
                                assigned.append((path.name, node.name))
    assert assigned and set(assigned) == {("pairing.py", "mark")}


# major: impossible image values


def _ob_filled_at_run_time(count=0, ops_address=0):
    image = Image()
    t, a = image.text, image.data_section
    ops = image.rdata
    ob_registration(image, a, operations=[], count=count, ops_address=ops_address)
    image.ptr(ops + 16, t + 0x40)
    image.u32(ops + 8, 1)
    image.stores += [(a + 2, 2, c(1)), (a + 32, 8, c(ops))]
    return image, a


def test_an_ob_registration_filled_at_run_time_is_decoded_under_the_run_time_values():
    """Major repro: image count 0 and NULL array, run-time count 1 and array; no doubt, the callback is confirmed."""
    image, a = _ob_filled_at_run_time()
    t = image.text
    decoded = decode_ob_registration(image.memory(writable=lambda _a: False), a)
    assert decoded.uncertain == [] and len(decoded.operations) == 1 and decoded.operations[0].conditional == ""
    assert any("OperationRegistrationCount holds 0x0 in the image, which ObRegisterCallbacks rejects" in n
               for n in decoded.notes)
    assert any("OperationRegistration holds 0x0 in the image, which is NULL" in n for n in decoded.notes)
    result = analyze([site("ObRegisterCallbacks", t, c(a), c(image.data_section + 0x900))],
                     image.memory(writable=lambda _a: False))
    (reg,) = result.registrations
    (pre,) = [cb for cb in reg.callbacks if cb.role == "ob_pre"]
    assert pre.address == t + 0x40 and not pre.uncertain
    assert not any("0x0" in u for u in reg.unresolved) and CONDITIONAL_KEY not in reg.details["Operations"][0]
    assert [p.confirmed for p in plan_functions(result, lambda _a: None)] == [True]


@pytest.mark.parametrize("stored", ["count", "pointer"])
def test_each_impossible_image_value_alone_is_no_alternative(stored):
    """Only the count (image 0) or only the array pointer (image NULL) is set at run time: no doubt either way."""
    image = Image()
    t, a, ops = image.text, image.data_section, image.rdata
    ob_registration(image, a, operations=[], count=0 if stored == "count" else 1,
                    ops_address=ops if stored == "count" else 0)
    image.ptr(ops + 16, t + 0x40)
    image.u32(ops + 8, 1)
    image.stores.append((a + 2, 2, c(1)) if stored == "count" else (a + 32, 8, c(ops)))
    decoded = decode_ob_registration(image.memory(), a)
    assert decoded.uncertain == [] and [op.conditional for op in decoded.operations] == [""]
    assert any("holds 0x0 in the image" in n for n in decoded.notes)
    if stored == "count":  # a real alternative (an image count of 2) is still followed both ways
        image.u16(a + 2, 2)
        image.ptr(ops + 32 + 16, t + 0x50)
        decoded = decode_ob_registration(image.memory(), a)
        assert decoded.uncertain and [bool(op.conditional) for op in decoded.operations] == [False, True]


def test_viable_drops_only_rejected_image_values_and_says_so():
    notes = []
    stored = Field(1, "runtime", static=0)
    assert viable(stored, "Count", lambda v: "is rejected" if v == 0 else None, notes) == (1,)
    assert notes == ["Count holds 0x0 in the image, which is rejected; only the run-time value 0x1 is followed"]
    notes.clear()
    assert viable(Field(1, "runtime", static=2), "Count", lambda v: None, notes) == (1, 2) and notes == []
    assert viable(Field(None, "runtime-unknown", static=0), "Count", lambda v: "x", notes) is None
    assert viable(Field(0), "Count", lambda v: "x", notes) == (0,) and notes == []  # a static value is not judged
    assert viable(Field(0, "runtime", static=3), "Count", lambda v: "x" if v == 0 else None, notes) == (0, 3)


def test_every_control_value_decoder_routes_through_viable():
    """Structural: each decoder that follows a control value both ways filters it through the single helper."""
    for name in ("ob_decode.py", "flt_decode.py"):
        text = (PACKAGE / "core" / name).read_text(encoding="utf-8")
        assert "viable(" in text, name
    ob = (PACKAGE / "core" / "ob_decode.py").read_text(encoding="utf-8")
    assert ob.count(".possible()") == 0  # the OB count and array pointer never bypass viable


# README accuracy: rendered details


def test_ob_registration_context_and_flt_size_are_rendered():
    image = Image()
    t, r = image.text, image.rdata
    ob_registration(image, r, operations=[(0, 1, t + 0x10, 0)], context=0x1234)
    flt = r + 0x1000
    flt_registration(image, flt, operations=[(0, 0, t + 0x20, 0)])
    result = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section)),
                      site("FltRegisterFilter", t + 0x10, UNK, c(flt), c(image.data_section + 8))], image.memory())
    ob, flt_reg = result.registrations
    assert ob.details["RegistrationContext"] == "0x1234" and flt_reg.details["Size"] == 112
    data = to_json(result)["registrations"]
    assert data[0]["details"]["RegistrationContext"] == "0x1234" and data[1]["details"]["Size"] == 112
    image.stores.append((r + 24, 8, UNK))
    (ob,) = analyze([site("ObRegisterCallbacks", t, c(r), c(image.data_section))], image.memory()).registrations
    assert ob.details["RegistrationContext"] == "unresolved" and "RegistrationContext" in ob.details["SetAtRunTime"]
    assert any(u.startswith("RegistrationContext is stored at run time") for u in ob.unresolved)


# minor: Ps* Remove flag not constant


def test_a_ps_routine_with_an_unresolved_remove_flag_is_only_possible():
    result = analyze([site("PsSetCreateProcessNotifyRoutine", 0x10, c(0x140001000), UNK)])
    (reg,) = result.registrations
    (cb,) = reg.callbacks
    assert not is_fact(cb) and "Remove flag is not a constant" in cb.uncertain
    (line,) = adapter._site_comments(result)[0x10][1]
    assert "registers 1 callback (1 of them only possible)" in line
    assert not any(p.confirmed for p in plan_functions(result, lambda _a: None))


# minor: caps in value resolution


class _Op:
    def __init__(self, name):
        self.name = name


class _Expr:
    def __init__(self, name, operands=()):
        self.operation = _Op(name)
        self.operands = list(operands)


def test_the_call_search_depth_cap_surfaces_at_least_n():
    expr = _Expr("MLIL_CALL")
    for _ in range(adapter.MAX_CALL_DEPTH + 5):
        expr = _Expr("MLIL_ADD", [expr])
    losses = adapter.Losses()
    bn.LOG.clear()
    assert adapter._calls_in(expr, losses=losses) == []
    assert adapter._calls_in(expr, losses=losses) == []
    warnings = losses.finish()
    assert losses.partial and any("nested deeper than" in w and "(2 times); at least 2" in w for w in warnings)
    assert sum(level == "warn" and "nested deeper than" in text for level, text, _l in bn.LOG) == 1
    shallow = _Expr("MLIL_ADD", [_Expr("MLIL_CALL")])
    assert len(adapter._calls_in(shallow, losses=adapter.Losses())) == 1


def test_the_dominator_cap_is_unknown_and_surfaces_at_least_n(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_DOMINATORS", 3)
    def_block = SimpleNamespace(start=0x100)
    blocks = [SimpleNamespace(start=0x200 + i) for i in range(10)] + [def_block]
    use = SimpleNamespace(instr_index=9, il_basic_block=SimpleNamespace(start=0x900, dominators=blocks))
    definition = SimpleNamespace(instr_index=1, il_basic_block=def_block)
    losses = adapter.Losses()
    with adapter._collecting(losses):
        assert adapter._dominates(definition, use) is False
    assert any("more than 3 dominators" in w and "at least 1" in w for w in losses.finish())
    use.il_basic_block.dominators = [def_block]
    losses = adapter.Losses()
    with adapter._collecting(losses):
        assert adapter._dominates(definition, use) is True
    assert losses.finish() == [] and not losses.partial
    bn.LOG.clear()
    adapter._capped(None, "a cap outside a scan")  # never silent
    assert any(level == "warn" and "a cap outside a scan" in text for level, text, _l in bn.LOG)


# polish: a stale view-level line


class _Commented:
    def __init__(self, comments=None):
        self.comments = dict(comments or {})

    def get_comment_at(self, address):
        return self.comments.get(address, "")

    def set_comment_at(self, address, text):
        self.comments[address] = text


class _View(_Commented):
    def __init__(self, function, comments):
        super().__init__(comments)
        self.function = function

    def get_function_at(self, address):
        return self.function

    def get_functions_containing(self, address):
        return [self.function] if self.function is not None else []


def test_a_stale_view_line_is_removed_once_the_function_exists():
    function = _Commented()
    view = _View(function, {0x40: "hand note\n[kcb] Old: unregisters (image); matches no registration found"})
    result = adapter.ApplyResult()
    problems = adapter.Problems(result.warnings)
    line = "[kcb] PsRemoveLoadImageNotifyRoutine: unregisters (image); matches a registration"
    adapter._annotate_site(view, 0x40, 0x10, [line], False, result, problems)
    assert view.comments[0x40] == "hand note" and function.comments[0x40] == line and result.warnings == []

    class Failing(_View):
        def get_comment_at(self, address):
            raise RuntimeError("view comment read failed")

    failing = Failing(function, {})
    adapter._annotate_site(failing, 0x40, 0x10, [line], False, result, problems)  # the cleanup failure is reported
    assert any("could not remove the earlier view comment at 0x40" in w for w in result.warnings)
    view = _View(None, {0x40: "[kcb] Old"})  # no function: the line stays on the view, replaced
    adapter._annotate_site(view, 0x40, None, [line], False, adapter.ApplyResult(), problems)
    assert view.comments[0x40] == line
