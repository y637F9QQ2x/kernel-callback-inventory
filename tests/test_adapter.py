"""The Binary Ninja adapter against the offline stand-in: call-site discovery, values, apply and remove."""

from __future__ import annotations

import binaryninja as bn
import pytest

from builders import Image, flt_registration, ob_registration
from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory.core.memory import StoreLoss
from kernel_callback_inventory.core.model import ArgValue

MLIL = bn.MLIL
const, load, call = bn.const, bn.load, bn.call

API_NAMES = ("FltRegisterFilter", "FltUnregisterFilter", "ObRegisterCallbacks", "ObUnRegisterCallbacks",
             "ExCreateCallback", "ExRegisterCallback", "ExUnregisterCallback", "PsSetLoadImageNotifyRoutine",
             "PsSetCreateProcessNotifyRoutineEx", "RtlInitUnicodeString")


class Driver:
    """A synthetic x64 driver: imports, DriverEntry, an unload routine, a thunk and the registration structures."""

    def __init__(self) -> None:
        image = Image()
        self.image = image
        base, t = image.base, image.text
        self.iat = {name: base + 0x7800 + 8 * i for i, name in enumerate(API_NAMES)}
        self.ps_process_type = base + 0x7900
        self.flt = image.rdata
        self.ob = image.data_section
        self.filter_handle = image.data_section + 0x800
        self.ob_handle = image.data_section + 0x808
        self.cb_object = image.data_section + 0x810
        self.cb_handle = image.data_section + 0x818
        self.entry, self.unload, self.thunk, self.helper = t, t + 0x400, t + 0x800, t + 0x900
        self.pre, self.post, self.ob_pre, self.image_notify = t + 0xA00, t + 0xB00, t + 0xC00, t + 0xD00
        self.process_notify, self.ex_callback, self.named = t + 0xE00, t + 0xF00, t + 0x1000
        flt_registration(image, self.flt, callbacks={"flt_unload": self.unload},
                         operations=[(0, 0, self.pre, self.post), (3, 0, self.named, 0)])
        ob_registration(image, self.ob, operations=[(0, 3, self.ob_pre, 0)])
        attributes = image.rdata + 0x900
        image.u32(attributes, 48)
        image.ptr(attributes + 16, image.rdata + 0x980)
        image.unicode_string(image.rdata + 0x980, "\\Callback\\PowerState", image.rdata + 0xA00)
        segments = [bn.Segment(t, 0x2000), bn.Segment(image.rdata, 0x5000, bn.SegmentFlag.SegmentReadable)]
        bv = bn.BinaryView(bytes(image.data), start=base, segments=segments)
        self.bv = bv
        for name, address in self.iat.items():
            bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, address, f"__imp_{name}"))
        bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportedDataSymbol, self.ps_process_type,
                                             "__imp_PsProcessType"))
        bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, self.named, "MyReadPre"))
        bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.FunctionSymbol, self.entry, "DriverEntry"))
        status, handle = bn.Variable("status"), bn.Variable("handle")
        entry = bv.add_fake_function(self.entry, 0x400)
        entry.set_mlil([
            MLIL("MLIL_STORE", t + 0x10, dest=const(self.ob + 0x100), src=load(self.ps_process_type), size=8),
            MLIL("MLIL_SET_VAR", t + 0x20, dest=status,
                 src=call(t + 0x20, self.iat["FltRegisterFilter"], MLIL("MLIL_VAR", src=bn.Variable("DriverObject")),
                          const(self.flt), const(self.filter_handle))),
            call(t + 0x30, self.iat["ObRegisterCallbacks"], const(self.ob), const(self.ob_handle)),
            call(t + 0x40, self.iat["ExCreateCallback"], const(self.cb_object), const(attributes), const(0, "MLIL_CONST"),
                 const(1, "MLIL_CONST")),
            call(t + 0x50, self.iat["ExRegisterCallback"], load(self.cb_object), const(self.ex_callback),
                 const(0, "MLIL_CONST"), output=[handle]),
            MLIL("MLIL_STORE", t + 0x58, dest=const(self.cb_handle), src=MLIL("MLIL_VAR", src=handle), size=8),
            call(t + 0x60, self.thunk, const(self.image_notify), dest_op="MLIL_CONST_PTR"),
            call(t + 0x70, self.iat["PsSetCreateProcessNotifyRoutineEx"], const(self.process_notify),
                 const(0, "MLIL_CONST")),
            call(t + 0x80, self.iat["PsSetCreateProcessNotifyRoutineEx"], const(image.rdata + 0x10),
                 const(0, "MLIL_CONST")),
        ])
        filter_var, ob_var = bn.Variable("filter"), bn.Variable("ob")
        unload = bv.add_fake_function(self.unload, 0x100)
        unload.set_mlil([
            MLIL("MLIL_SET_VAR", self.unload + 0x8, dest=filter_var, src=load(self.filter_handle)),
            call(self.unload + 0x10, self.iat["FltUnregisterFilter"], MLIL("MLIL_VAR", src=filter_var)),
            MLIL("MLIL_SET_VAR", self.unload + 0x18, dest=ob_var, src=load(self.ob_handle)),
            call(self.unload + 0x20, self.iat["ObUnRegisterCallbacks"], MLIL("MLIL_VAR", src=ob_var)),
            call(self.unload + 0x30, self.iat["ExUnregisterCallback"], load(self.cb_handle)),
            call(self.unload + 0x40, self.iat["PsSetCreateProcessNotifyRoutineEx"], const(self.process_notify),
                 const(1, "MLIL_CONST")),
        ])
        thunk = bv.add_fake_function(self.thunk, 0x10)
        arg1 = bn.Variable("arg1")
        thunk.set_parameters(arg1)
        thunk.set_mlil([MLIL("MLIL_TAILCALL", self.thunk, dest=MLIL("MLIL_IMPORT",
                                                                    constant=self.iat["PsSetLoadImageNotifyRoutine"]),
                             params=[MLIL("MLIL_VAR", src=arg1)], output=[])])
        bv.add_fake_function(self.named, 0x40)


@pytest.fixture
def driver():
    return Driver()


# argument values


def var(name="v", value=None):
    return MLIL("MLIL_VAR", src=bn.Variable(name), value=value)


def test_arg_value_kinds():
    assert adapter.arg_value(const(0x10)) == ArgValue("const", 0x10)
    assert adapter.arg_value(MLIL("MLIL_IMPORT", constant=0x20)) == ArgValue("const", 0x20)
    assert adapter.arg_value(MLIL("MLIL_EXTERN_PTR", constant=0x20, offset=4)) == ArgValue("const", 0x24)
    assert adapter.arg_value(MLIL("MLIL_ADD", left=const(0x100), right=const(8, "MLIL_CONST"))) == \
        ArgValue("const", 0x108)
    assert adapter.arg_value(MLIL("MLIL_ADD", left=var(), right=const(8))).kind == "unknown"
    assert adapter.arg_value(MLIL("MLIL_ADDRESS_OF", src=bn.Variable("s"))) == ArgValue("stack", 0)
    assert adapter.arg_value(MLIL("MLIL_ADDRESS_OF_FIELD", src=bn.Variable("s"), offset=8)).kind == "stack"
    assert adapter.arg_value(load(0x5000)) == ArgValue("load", 0x5000)
    assert adapter.arg_value(MLIL("MLIL_LOAD_STRUCT", src=const(0x5000), offset=8)) == ArgValue("load", 0x5008)
    assert adapter.arg_value(MLIL("MLIL_LOAD", src=var())).kind == "unknown"
    assert adapter.arg_value(MLIL("MLIL_ZX", src=const(1, "MLIL_CONST"))) == ArgValue("const", 1)
    assert adapter.arg_value(var(value=bn.RegisterValue(bn.RegisterValueType.ConstantPointerValue, 0x77))) == \
        ArgValue("const", 0x77)
    assert adapter.arg_value(var(value=bn.RegisterValue(bn.RegisterValueType.StackFrameOffset, -8))).kind == "stack"
    assert adapter.arg_value(var(value=bn.RegisterValue(bn.RegisterValueType.ConstantValue, -1))).kind == "unknown"
    assert adapter.arg_value(None).kind == "unknown" and adapter.arg_value(object()).kind == "unknown"
    assert adapter.arg_value(const(5), depth=adapter.MAX_VALUE_DEPTH + 1).kind == "unknown"


def test_arg_value_follows_single_definitions():
    x, y = bn.Variable("x"), bn.Variable("y")
    fake = bn.BinaryView(b"\x00" * 16).add_fake_function(0)
    fake.set_mlil([MLIL("MLIL_SET_VAR", 1, dest=x, src=load(0x5000)),
                   MLIL("MLIL_SET_VAR", 2, dest=y, src=const(1)), MLIL("MLIL_SET_VAR", 3, dest=y, src=const(2)),
                   call(4, 0x99, MLIL("MLIL_VAR", src=x), MLIL("MLIL_VAR", src=y))])
    params = fake.mlil[3].params
    assert adapter.arg_value(params[0]) == ArgValue("load", 0x5000)
    assert adapter.arg_value(params[1]).kind == "unknown"  # two definitions


def test_helpers_tolerate_odd_objects():
    class Broken:
        operation = bn.MediumLevelILOperation.MLIL_VAR

        @property
        def value(self):
            raise RuntimeError("x")

        @property
        def function(self):
            raise RuntimeError("y")

    assert adapter.arg_value(Broken()).kind == "unknown"

    class Params:
        src = [const(1)]

    class UntypedCall:
        params = Params()

    assert adapter._params(UntypedCall()) == Params.src
    assert adapter._result_slot(object()) is None
    assert adapter._mlil_at(object(), 0) == []
    assert adapter._code_refs(object(), 0) == []
    assert adapter._calls_in(None) == [] and adapter._function_name(object()) == ""


# discovery


def test_find_api_targets(driver):
    targets = adapter.find_api_targets(driver.bv)
    assert targets[driver.iat["FltRegisterFilter"]] == "FltRegisterFilter"
    assert driver.ps_process_type not in targets and len(targets) == len(API_NAMES)


def test_collect_sites(driver):
    collected = adapter.collect_sites(driver.bv)
    sites = {(s.api, s.address): s for s in collected.sites}
    t = driver.image.text
    flt = sites[("FltRegisterFilter", t + 0x20)]
    assert flt.function == "DriverEntry" and flt.function_start == driver.entry
    assert [a.kind for a in flt.args] == ["unknown", "const", "const"]
    assert sites[("ExRegisterCallback", t + 0x50)].result_slot == driver.cb_handle
    assert sites[("ExRegisterCallback", t + 0x50)].args[0] == ArgValue("load", driver.cb_object)
    assert sites[("FltUnregisterFilter", driver.unload + 0x10)].args[0] == ArgValue("load", driver.filter_handle)
    image_site = sites[("PsSetLoadImageNotifyRoutine", t + 0x60)]  # through the jump thunk
    assert image_site.args[0] == ArgValue("const", driver.image_notify)
    assert not collected.partial and collected.refs > 0


def test_collect_sites_progress_cancel_and_caps(driver, monkeypatch):
    progress = []
    monkeypatch.setattr(adapter, "PROGRESS_EVERY", 1)
    adapter.collect_sites(driver.bv, progress=progress.append)
    assert progress and progress[0].startswith("Reading call sites")
    cancelled = adapter.collect_sites(driver.bv, cancelled=lambda: True)
    assert cancelled.partial and cancelled.sites == []
    monkeypatch.setattr(adapter, "MAX_REFS", 2)
    capped = adapter.collect_sites(driver.bv)
    assert capped.partial and any("at least" in w for w in capped.warnings)
    assert bn.LOG and bn.LOG[-1][0] == "warn"
    monkeypatch.setattr(adapter, "MAX_SYMBOLS", 1)
    warnings = []
    adapter.find_api_targets(driver.bv, warnings)
    assert warnings and "at least" in warnings[0]


def test_runtime_stores(driver):
    stores = adapter.runtime_stores(driver.bv, driver.ob, 0x200)
    assert stores == [(driver.ob + 0x100, 8, ArgValue("load", driver.ps_process_type))]
    fn = driver.bv.get_function_at(driver.entry)
    fn.set_mlil(list(fn.mlil.instructions)[:0] + [
        MLIL("MLIL_STORE_STRUCT", 0x10, dest=const(driver.ob), offset=0x110, src=const(driver.ob_pre), size=8),
        MLIL("MLIL_STORE", 0x20, dest=var(), src=const(1), size=8),
        MLIL("MLIL_STORE", 0x30, dest=const(driver.ob + 0x1000), src=const(1), size=8)])
    assert adapter.runtime_stores(driver.bv, driver.ob, 0x200) == [(driver.ob + 0x110, 8,
                                                                     ArgValue("const", driver.ob_pre))]


def test_jump_thunks_tail_calls_and_shared_instructions():
    image = Image()
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat, "PsSetCreateThreadNotifyRoutine"))
    jump_thunk = bv.add_fake_function(t + 0x100, 0x10)
    jump_thunk.set_mlil([MLIL("MLIL_JUMP", t + 0x100, dest=load(iat))])
    big = bv.add_fake_function(t + 0x200, 0x100)
    big.set_mlil([MLIL("MLIL_SET_VAR", t + 0x200, dest=bn.Variable("a"), src=const(1)),
                  MLIL("MLIL_SET_VAR", t + 0x204, dest=bn.Variable("b"), src=const(2)),
                  call(t + 0x210, iat, const(t + 0x600), op="MLIL_TAILCALL"),
                  MLIL("MLIL_JUMP", t + 0x220, dest=load(iat))])
    caller = bv.add_fake_function(t + 0x400, 0x100)
    caller.set_mlil([call(t + 0x410, t + 0x100, const(t + 0x500), dest_op="MLIL_CONST_PTR"),
                     MLIL("MLIL_SET_VAR", t + 0x420, dest=bn.Variable("x"), src=const(5)),
                     call(t + 0x420, iat, const(t + 0x700))])
    sites = sorted((s.address, s.args[0].value) for s in adapter.collect_sites(bv).sites)
    assert sites == [(t + 0x210, t + 0x600), (t + 0x410, t + 0x500), (t + 0x420, t + 0x700)]
    assert adapter._is_thunk(jump_thunk) and not adapter._is_thunk(big) and not adapter._is_thunk(object())


# scan + apply


def test_scan_builds_the_inventory(driver):
    result = adapter.scan(driver.bv)
    inventory = result.inventory
    regs = {r.site.api: r for r in inventory.registrations if r.site.address != driver.image.text + 0x80}
    assert regs["FltRegisterFilter"].status == "paired"
    assert regs["ObRegisterCallbacks"].status == "paired"
    assert regs["ObRegisterCallbacks"].details["Operations"][0]["ObjectType"] == "PsProcessType"
    assert regs["ExRegisterCallback"].status == "paired"
    assert regs["ExRegisterCallback"].details["CallbackObject"] == "\\Callback\\PowerState"
    assert regs["PsSetCreateProcessNotifyRoutineEx"].status == "paired"
    assert regs["PsSetLoadImageNotifyRoutine"].status == "unpaired"
    plans = {p.address: p for p in result.plans}
    assert plans[driver.named].new_name is None and not plans[driver.named].default_named
    assert plans[driver.pre].new_name == f"FltPreCreate_{driver.pre:X}"
    assert result.sites == len(adapter.collect_sites(driver.bv).sites)


def test_apply_creates_names_types_and_annotates_in_one_undo_step(driver):
    bv = driver.bv
    result = adapter.scan(bv)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert bv.undo_groups == 1
    assert bv.get_function_at(driver.pre) is not None and applied.created >= 5
    assert bv.get_symbol_at(driver.pre).name == f"FltPreCreate_{driver.pre:X}"
    assert bv.get_symbol_at(driver.named).name == "MyReadPre"
    pre = bv.get_function_at(driver.pre)
    assert pre.has_user_type and str(pre.type) == "int32_t (void* Data, void* FltObjects, void** CompletionContext)"
    assert not bv.get_function_at(driver.named).has_user_type
    assert any("not in an executable segment" in w for w in applied.warnings)  # the .rdata "routine"
    entry = bv.get_function_at(driver.entry)
    comment = entry.get_comment_at(driver.image.text + 0x20)
    assert comment.startswith("[kcb] FltRegisterFilter: registers") and "pairing paired" in comment
    assert entry.address_tags[driver.image.text + 0x20][0].type.name == adapter.TAG_TYPE
    unload = bv.get_function_at(driver.unload)
    assert "matches a registration" in unload.get_comment_at(driver.unload + 0x10)
    assert bv.get_symbol_at(driver.unload).name == f"FilterUnload_{driver.unload:X}"
    assert applied.renamed == len(applied.names) and applied.typed >= 5


def test_apply_uses_wdk_types_when_available(driver):
    bv = driver.bv
    bv.known_types |= {"FLT_PREOP_CALLBACK_STATUS", "PFLT_CALLBACK_DATA", "PCFLT_RELATED_OBJECTS", "PVOID"}
    adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    assert str(bv.get_function_at(driver.pre).type) == \
        "FLT_PREOP_CALLBACK_STATUS (PFLT_CALLBACK_DATA Data, PCFLT_RELATED_OBJECTS FltObjects, PVOID* CompletionContext)"


def test_apply_x86_uses_stdcall():
    image = Image(4)
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, arch=bn.Architecture("x86", 4),
                       platform=bn.Platform("windows-x86"), segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat, "__imp__PsSetLoadImageNotifyRoutine@4"))
    bv.add_fake_function(t).set_mlil([call(t + 4, iat, const(t + 0x100), dest_op="MLIL_CONST_PTR")])
    result = adapter.scan(bv)
    adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert str(bv.get_function_at(t + 0x100).type) == "void __stdcall (void* FullImageName, void* ProcessId, void* ImageInfo)"


def test_apply_options_off(driver):
    bv = driver.bv
    applied = adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions(False, False, False, False))
    assert (applied.created, applied.renamed, applied.typed, applied.comments, applied.tags) == (0, 0, 0, 0, 0)
    assert bv.get_function_at(driver.pre) is None


def test_apply_types_without_rename_keep_the_default_name(driver):
    bv = driver.bv
    applied = adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions(rename=False))
    assert applied.renamed == 0 and applied.typed >= 1
    assert bv.get_symbol_at(driver.pre) is None and bv.get_function_at(driver.pre).has_user_type


def test_rescan_is_idempotent(driver):
    bv = driver.bv
    adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    entry = bv.get_function_at(driver.entry)
    first = entry.get_comment_at(driver.image.text + 0x20)
    second_scan = adapter.scan(bv)
    applied = adapter.apply_results(bv, second_scan, adapter.ApplyOptions())
    assert entry.get_comment_at(driver.image.text + 0x20) == first
    assert applied.renamed == 0 and applied.created == 0 and applied.typed == 0
    assert len(entry.address_tags[driver.image.text + 0x20]) == 1


def test_comments_keep_user_text_and_land_on_the_view_without_a_function(driver):
    bv = driver.bv
    entry = bv.get_function_at(driver.entry)
    entry.set_comment_at(driver.image.text + 0x30, "user note")
    result = adapter.scan(bv)
    result.inventory.registrations[0].site = result.inventory.registrations[0].site.__class__(
        "FltRegisterFilter", 0x150000000, function_start=None)
    adapter.apply_results(bv, result, adapter.ApplyOptions(create_functions=False))
    assert entry.get_comment_at(driver.image.text + 0x30).startswith("user note\n[kcb] ObRegisterCallbacks")
    assert bv.get_comment_at(0x150000000).startswith("[kcb] FltRegisterFilter")


def test_state_report_and_remove(driver):
    bv = driver.bv
    result = adapter.scan(bv)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    stored = adapter.store_state(bv, "T", result, applied)
    assert adapter.stored_state(bv)["markdown"] == stored["markdown"] and '"format": "kernel-callback-inventory"' in \
        stored["json"]
    assert stored["names"] and stored["comment_sites"] and stored["tag_sites"]
    bv.get_function_at(driver.entry).set_comment_at(driver.entry + 0x300, "x\n[kcb] stale")
    bv.set_comment_at(driver.entry + 0x310, "[kcb] stale view comment")
    renamed = stored["names"][0]
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, renamed[0], "UserRenamedIt"))
    comments, tags, names = adapter.remove_annotations(bv)
    assert comments >= len(stored["comment_sites"]) and tags == len(stored["tag_sites"])
    assert names == len(stored["names"]) - 1
    assert bv.get_symbol_at(renamed[0]).name == "UserRenamedIt"
    entry = bv.get_function_at(driver.entry)
    assert entry.get_comment_at(driver.image.text + 0x20) == "" and entry.address_tags == {}
    assert bv.get_comment_at(driver.entry + 0x310) == ""
    assert adapter.stored_state(bv)["names"] == [] and bv.undo_groups == 2
    assert adapter.remove_annotations(bn.BinaryView(b"")) == (0, 0, 0)


def test_store_state_merges_previous_annotations(driver):
    bv = driver.bv
    result = adapter.scan(bv)
    first = adapter.store_state(bv, "T", result, adapter.ApplyResult(names=[(1, "A")], comment_sites=[5],
                                                                     tag_sites=[(1, 5)]))
    second = adapter.store_state(bv, "T", result, None)
    assert second["names"] == first["names"] == [[1, "A"]] and second["comment_sites"] == [5]
    bv.store_metadata(adapter.METADATA_KEY, {"format": adapter.METADATA_FORMAT, "version": 1,
                                             "names": [[1], [1, 2], "x"], "comment_sites": "bad",
                                             "tag_sites": [[1, "a"]]})
    third = adapter.store_state(bv, "T", result, None)
    assert third["names"] == [] and third["comment_sites"] == [] and third["tag_sites"] == []


def test_stored_state_rejects_other_payloads():
    bv = bn.BinaryView(b"")
    assert adapter.stored_state(bv) is None
    bv.store_metadata(adapter.METADATA_KEY, {"format": "other"})
    assert adapter.stored_state(bv) is None
    bv.store_metadata(adapter.METADATA_KEY, {"format": adapter.METADATA_FORMAT, "version": 99})
    assert adapter.stored_state(bv) is None
    assert adapter.stored_state(object()) is None


# fault injection


class Faulty:
    """Wrap a view so that the named methods raise."""

    def __init__(self, view, *failing):
        self._view = view
        self._failing = set(failing)

    def __getattr__(self, name):
        if name in self._failing:
            def fail(*args, **kwargs):
                raise RuntimeError(f"{name} failed")
            return fail
        return getattr(self._view, name)


@pytest.mark.parametrize("failing", [
    ("get_symbols",), ("get_code_refs",), ("read",), ("get_symbol_at",), ("get_function_at",),
    ("create_user_function",), ("define_user_symbol",), ("parse_type_string",), ("get_tag_type",),
    ("set_comment_at", "get_comment_at"), ("store_metadata",), ("query_metadata",), ("get_segment_at",),
    ("get_functions_containing",), ("undefine_user_symbol",),
])
def test_every_view_call_may_fail(driver, failing):
    view = Faulty(driver.bv, *failing)
    result = adapter.scan(view)
    applied = adapter.apply_results(view, result, adapter.ApplyOptions())
    adapter.store_state(view, "T", result, applied)
    adapter.remove_annotations(view)
    assert isinstance(applied.warnings, list)


def test_function_level_faults(driver, monkeypatch):
    bv = driver.bv
    result = adapter.scan(bv)

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(bn.Function, "set_comment_at", broken)
    monkeypatch.setattr(bn.Function, "add_tag", broken)
    monkeypatch.setattr(bn.Function, "set_user_type", broken)
    applied = adapter.apply_results(bv, result, adapter.ApplyOptions())
    assert any("could not comment" in w for w in applied.warnings)
    assert any("could not tag" in w for w in applied.warnings)
    assert any("could not apply a prototype" in w for w in applied.warnings)
    monkeypatch.setattr(bn.Function, "remove_user_address_tags_of_type", broken)
    adapter.store_state(bv, "T", result, adapter.ApplyResult(tag_sites=[(driver.entry, driver.entry + 0x20)]))
    adapter.remove_annotations(bv)
    assert any("could not remove the tag" in entry[1] for entry in bn.LOG)


def test_cancel_during_apply(driver):
    applied = adapter.apply_results(driver.bv, adapter.scan(driver.bv), adapter.ApplyOptions(), cancelled=lambda: True)
    assert applied.created == 0 and "at least" in applied.warnings[0]
    assert adapter.remove_annotations(driver.bv, cancelled=lambda: True) == (0, 0, 0)


def test_logging_and_ui_helpers(monkeypatch):
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", adapter.LOGGER_NAME)
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: 1 / 0)
    assert adapter.ui_enabled() is False
    for kwargs, icon in (({}, bn.MessageBoxIcon.InformationIcon), ({"error": True}, bn.MessageBoxIcon.ErrorIcon),
                         ({"warning": True}, bn.MessageBoxIcon.WarningIcon)):
        adapter.show_message("T", "x", **kwargs)
        assert bn.MESSAGES[-1][3] == icon
    adapter.show_report(None, "T", "md", "pt")
    assert bn.REPORTS[-1] == (None, "T", "md", "pt")


# tail-call wrappers and thunks


def test_tail_call_wrapper_in_an_unload_routine_is_recorded(driver):
    """``return FltUnregisterFilter(gFilterHandle)`` is a wrapper with a real argument, not a jump thunk."""
    unload = driver.bv.get_function_at(driver.unload)
    unload.set_mlil([MLIL("MLIL_TAILCALL", driver.unload, dest=load(driver.iat["FltUnregisterFilter"]),
                          params=[load(driver.filter_handle)], output=[])])
    result = adapter.scan(driver.bv)
    inventory = result.inventory
    (unreg,) = [u for u in inventory.unregistrations if u.site.api == "FltUnregisterFilter"]
    assert unreg.site.address == driver.unload and unreg.identity == ("load", driver.filter_handle)
    (flt,) = [r for r in inventory.registrations if r.site.api == "FltRegisterFilter"]
    assert flt.status == "paired" and inventory.warnings == [] and not inventory.partial


def test_one_line_helper_with_constant_arguments_is_recorded():
    image = Image()
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat,
                                         "__imp_PsSetCreateProcessNotifyRoutineEx"))
    helper = bv.add_fake_function(t + 0x100, 0x10)
    helper.set_mlil([call(t + 0x100, iat, const(t + 0x500), const(1, "MLIL_CONST"), op="MLIL_TAILCALL")])
    caller = bv.add_fake_function(t + 0x200, 0x10)
    caller.set_mlil([call(t + 0x200, iat, const(t + 0x500), const(0, "MLIL_CONST"))])
    result = adapter.scan(bv)
    (reg,) = result.inventory.registrations
    (unreg,) = result.inventory.unregistrations
    assert reg.status == "paired" and unreg.site.address == t + 0x100


def test_thunk_only_referenced_by_data_keeps_its_call():
    image = Image()
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat, "__imp_ObUnRegisterCallbacks"))
    thunk = bv.add_fake_function(t + 0x100, 0x10)
    a = bn.Variable("a")
    thunk.set_parameters(a)
    thunk.set_mlil([MLIL("MLIL_TAILCALL", t + 0x100, dest=load(iat), params=[MLIL("MLIL_VAR", src=a)], output=[])])
    assert adapter._is_thunk(thunk, thunk.mlil[0])
    sites = adapter.collect_sites(bv).sites
    assert [(s.api, s.address, s.args[0].kind) for s in sites] == [("ObUnRegisterCallbacks", t + 0x100, "unknown")]


def test_thunk_chains_are_followed_and_capped(monkeypatch):
    image = Image()
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat, "PsSetLoadImageNotifyRoutine"))
    first = bv.add_fake_function(t + 0x100, 0x10)
    first.set_mlil([MLIL("MLIL_JUMP", t + 0x100, dest=load(iat))])
    second = bv.add_fake_function(t + 0x200, 0x10)
    p = bn.Variable("p")
    second.set_parameters(p)
    second.set_mlil([call(t + 0x200, t + 0x100, MLIL("MLIL_ZX", src=MLIL("MLIL_VAR", src=p)),
                          op="MLIL_TAILCALL", dest_op="MLIL_CONST_PTR")])
    caller = bv.add_fake_function(t + 0x300, 0x10)
    caller.set_mlil([call(t + 0x300, t + 0x200, const(t + 0x700), dest_op="MLIL_CONST_PTR")])
    collected = adapter.collect_sites(bv)
    assert [(s.address, s.args[0]) for s in collected.sites] == [(t + 0x300, ArgValue("const", t + 0x700))]
    assert not collected.partial
    monkeypatch.setattr(adapter, "MAX_THUNK_DEPTH", 1)
    collected = adapter.collect_sites(bv)
    assert [s.address for s in collected.sites] == [t + 0x200] and collected.partial
    assert any("more than 1 thunks away" in w for w in collected.warnings) and bn.LOG[-1][0] == "warn"


def test_parameter_check_is_conservative():
    assert not adapter._is_parameter(const(1)) and not adapter._is_parameter(None)

    class Odd:
        operation = bn.MediumLevelILOperation.MLIL_VAR
        src = bn.Variable("x")

        @property
        def function(self):
            raise RuntimeError("no function")

    assert not adapter._is_parameter(Odd())


# fault injection: no silent loss


def _signature(result):
    inventory = result.inventory
    regs = sorted((r.site.api, r.site.address, r.status, tuple(sorted((cb.role, cb.address) for cb in r.callbacks)),
                   repr(sorted(r.details.items(), key=lambda item: item[0])))
                  for r in inventory.registrations)
    unregs = sorted((u.site.api, u.site.address, repr(u.identity)) for u in inventory.unregistrations)
    plans = sorted((p.address, p.new_name, p.default_named) for p in result.plans)
    return regs, unregs, plans


def _raise(*args, **kwargs):
    raise RuntimeError("injected failure")


def _inject_view(name):
    def inject(driver, monkeypatch):
        return Faulty(driver.bv, name)
    return inject


def _inject_class(owner, name, prop=False):
    def inject(driver, monkeypatch):
        monkeypatch.setattr(owner, name, property(_raise) if prop else _raise)
        return driver.bv
    return inject


def _inject_module(module, name, value):
    def inject(driver, monkeypatch):
        monkeypatch.setattr(module, name, value)
        return driver.bv
    return inject


def _memory_module():
    from kernel_callback_inventory.core import memory
    return memory


FAULTS = {
    "get_symbols": _inject_view("get_symbols"),
    "get_code_refs": _inject_view("get_code_refs"),
    "read": _inject_view("read"),
    "get_symbol_at": _inject_view("get_symbol_at"),
    "get_function_at": _inject_view("get_function_at"),
    "Function.get_llil_at": _inject_class(bn.Function, "get_llil_at"),
    "MLIL.operands": _inject_class(bn.MLIL, "operands", prop=True),
    "runtime_stores": _inject_module(adapter, "runtime_stores", _raise),
    "MAX_STORE_REFS": _inject_module(adapter, "MAX_STORE_REFS", 0),
    "MAX_STORES": _inject_module(_memory_module(), "MAX_STORES", 0),
    "MAX_REFS": _inject_module(adapter, "MAX_REFS", 3),
    # Value resolution and thunk detection read these outside the IL attribute guard.
    "MediumLevelILFunction.get_var_definitions": _inject_class(bn.MediumLevelILFunction, "get_var_definitions"),
    "Function.parameter_vars": _inject_class(bn.Function, "parameter_vars", prop=True),
    "Function.mlil": _inject_class(bn.Function, "mlil", prop=True),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_a_failed_read_or_cap_never_drops_data_silently(driver, monkeypatch, fault):
    """Property: under any injected fault the result is unchanged, or it is partial, warned and logged at warn."""
    baseline = _signature(adapter.scan(Driver().bv))
    view = FAULTS[fault](driver, monkeypatch)
    bn.LOG.clear()
    result = adapter.scan(view)
    if _signature(result) == baseline:
        return
    inventory = result.inventory
    assert inventory.partial, fault
    assert inventory.warnings, fault
    assert any(level == "warn" for level, _text, _logger in bn.LOG), fault


@pytest.mark.parametrize("fault", ["get_code_refs", "Function.get_llil_at", "MAX_STORE_REFS", "runtime_stores"])
def test_the_reviewed_faults_are_reported(driver, monkeypatch, fault):
    view = FAULTS[fault](driver, monkeypatch)
    bn.LOG.clear()
    inventory = adapter.scan(view).inventory
    assert inventory.partial and inventory.warnings and any(entry[0] == "warn" for entry in bn.LOG)
    if fault in ("MAX_STORE_REFS", "runtime_stores"):
        (ob,) = [r for r in inventory.registrations if r.site.api == "ObRegisterCallbacks"]
        assert ob.details["Operations"][0]["ObjectType"] == "unresolved"


def test_unreadable_function_names_are_never_renamed(driver):
    view = Faulty(driver.bv, "get_function_at")
    plans = adapter.scan(view).plans
    assert plans and all(p.new_name is None and not p.default_named for p in plans)


def test_api_less_views_are_reported():
    warnings = []
    assert adapter.find_api_targets(object(), warnings) == {} and "cannot list its symbols" in warnings[0]
    bn.LOG.clear()
    assert adapter._code_refs(object(), 0) == [] and bn.LOG[-1][0] == "warn"
    losses = adapter.Losses()
    adapter._mlil_at(object(), 0, losses)
    adapter._mlil_at(object(), 4, losses)
    assert losses.partial and "failed 2 times" in losses.finish()[0]


def test_rescan_keeps_hand_made_tags_at_new_sites(driver):
    bv = driver.bv
    bv.create_tag_type(adapter.TAG_TYPE, adapter.TAG_ICON)
    entry = bv.get_function_at(driver.entry)
    site = driver.image.text + 0x30
    entry.add_tag(adapter.TAG_TYPE, "my own note", site)
    adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    assert [t.data for t in entry.address_tags[site]][0] == "my own note"
    assert len(entry.address_tags[site]) == 2


# cancellation and stored state


def test_cancel_during_apply_annotates_nothing(driver):
    applied = adapter.apply_results(driver.bv, adapter.scan(driver.bv), adapter.ApplyOptions(), cancelled=lambda: True)
    assert applied.cancelled and applied.comments == 0 and applied.tags == 0
    assert applied.comment_sites == [] and applied.tag_sites == []
    assert any("no call site was annotated" in w for w in applied.warnings)


def test_cancel_while_annotating_stops_at_the_next_site(driver):
    calls = []

    def cancel_late():
        calls.append(1)
        return len(calls) > len(scan.plans) + 2  # every function is processed, then two sites are annotated

    scan = adapter.scan(driver.bv)
    applied = adapter.apply_results(driver.bv, scan, adapter.ApplyOptions(), cancelled=cancel_late)
    assert applied.cancelled and len(applied.comment_sites) == 2
    assert any("annotating was cancelled; at least" in w for w in applied.warnings)


def test_remove_annotations_honours_cancel_and_keeps_its_state(driver):
    bv = driver.bv
    result = adapter.scan(bv)
    stored = adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
    sites, tags, names = stored["comment_sites"], stored["tag_sites"], stored["names"]
    assert sites and tags and names
    assert adapter.remove_annotations(bv, cancelled=lambda: True) == (0, 0, 0)
    state = adapter.stored_state(bv)
    assert state["comment_sites"] == sites and state["tag_sites"] == tags and state["names"] == names
    assert any("removing annotations was cancelled" in entry[1] for entry in bn.LOG)
    ticks = []
    comments, removed_tags, removed_names = adapter.remove_annotations(
        bv, cancelled=lambda: ticks.append(1) or len(ticks) > 3)
    assert comments >= 1 and removed_tags == 0 and removed_names == 0
    state = adapter.stored_state(bv)
    assert len(state["comment_sites"]) == len(sites) - 3 and state["tag_sites"] == tags
    comments, removed_tags, removed_names = adapter.remove_annotations(bv)
    assert removed_tags == len(tags) and removed_names == len(names) and comments >= len(sites) - 3
    entry = bv.get_function_at(driver.entry)
    assert entry.get_comment_at(driver.image.text + 0x20) == "" and entry.address_tags == {}
    assert adapter.stored_state(bv)["comment_sites"] == [] and adapter.remove_annotations(bv) == (0, 0, 0)


def test_failed_removals_stay_in_the_state(driver, monkeypatch):
    bv = driver.bv
    result = adapter.scan(bv)
    adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(bn.Function, "remove_user_address_tags_of_type", broken)
    monkeypatch.setattr(bn.BinaryView, "undefine_user_symbol", broken)
    monkeypatch.setattr(bn.Function, "set_comment_at", broken)
    adapter.remove_annotations(bv)
    state = adapter.stored_state(bv)
    assert state["tag_sites"] and state["names"] and state["comment_sites"]


def test_rescans_do_not_grow_the_stored_state(driver):
    bv = driver.bv
    sizes = []
    for _ in range(3):
        result = adapter.scan(bv)
        stored = adapter.store_state(bv, "T", result, adapter.apply_results(bv, result, adapter.ApplyOptions()))
        sizes.append((len(stored["comment_sites"]), len(stored["tag_sites"]), len(stored["names"])))
    assert sizes[0] == sizes[1] == sizes[2] and sizes[0][1] > 0


def test_created_counts_only_functions_that_exist(driver, monkeypatch):
    bv = driver.bv
    monkeypatch.setattr(type(bv), "create_user_function", lambda self, address, platform=None: None)
    applied = adapter.apply_results(bv, adapter.scan(bv), adapter.ApplyOptions())
    assert applied.created == 0
    assert any("no function exists" in w for w in applied.warnings)


# fault injection: IL objects

#: Every attribute the adapter reads from an IL instruction, call or reference.
IL_ATTRIBUTES = ("operation", "operands", "dest", "src", "params", "output", "constant", "offset", "value",
                 "function", "instr_index", "address", "size", "left", "right")


class _BrokenIter:
    def __iter__(self):
        raise RuntimeError("injected iteration failure")


def _il_fault(owner, name, mode):
    def inject(driver, monkeypatch):
        if mode == "raise":
            monkeypatch.setattr(owner, name, property(_raise), raising=False)
        elif mode == "empty":
            monkeypatch.setattr(owner, name, property(lambda self: None), raising=False)
        else:
            monkeypatch.setattr(owner, name, property(lambda self: _BrokenIter()), raising=False)
        return driver.bv
    return inject


IL_FAULTS = {f"MLIL.{name}:{mode}": _il_fault(bn.MLIL, name, mode)
             for name in IL_ATTRIBUTES for mode in ("raise", "empty", "broken-iter")}
IL_FAULTS.update({f"ReferenceSource.{name}:raise": _il_fault(bn.ReferenceSource, name, "raise")
                  for name in ("function", "address")})


@pytest.mark.parametrize("fault", sorted(IL_FAULTS))
def test_a_failing_il_attribute_never_stops_the_scan(driver, monkeypatch, fault):
    """Property: any IL attribute that raises, is empty or cannot be iterated still yields a scan result.

    When an attribute raises and the result differs from the fault-free one, the
    inventory is partial, warned and logged at warn level.
    """
    baseline = _signature(adapter.scan(Driver().bv))
    view = IL_FAULTS[fault](driver, monkeypatch)
    bn.LOG.clear()
    result = adapter.scan(view)
    assert isinstance(result, adapter.ScanResult)
    if not fault.endswith(":raise") or _signature(result) == baseline:
        return  # an empty or odd value is a value the view gave, not a failed read
    inventory = result.inventory
    assert inventory.partial, fault
    assert inventory.warnings, fault
    assert any(level == "warn" for level, _text, _logger in bn.LOG), fault


@pytest.mark.parametrize("attribute,what", [("output", "reading where a call result is stored"),
                                            ("dest", "reading a call instruction")])
def test_the_inspected_il_faults_keep_the_inventory(driver, monkeypatch, attribute, what):
    """The inspection repro: a raising ``output`` or ``dest`` used to stop the scan with no inventory."""
    monkeypatch.setattr(bn.MLIL, attribute, property(lambda self: _BrokenIter() if attribute == "output"
                                                     else _raise()), raising=False)
    inventory = adapter.scan(driver.bv).inventory
    assert inventory.partial and any(w.startswith(what) for w in inventory.warnings)
    if attribute == "output":  # every call is still recorded, only the result slot is unknown
        assert {r.site.api for r in inventory.registrations} >= {"FltRegisterFilter", "ObRegisterCallbacks"}


def test_a_failing_argument_is_unknown_and_reported(driver, monkeypatch):
    original = adapter.arg_value

    def flaky(expr, depth=0):
        if adapter._op(expr) == "MLIL_IMPORT" or getattr(expr, "constant", None) == driver.flt:
            raise RuntimeError("injected argument failure")
        return original(expr, depth)

    monkeypatch.setattr(adapter, "arg_value", flaky)
    collected = adapter.collect_sites(driver.bv)
    flt = [s for s in collected.sites if s.api == "FltRegisterFilter"]
    assert flt and flt[0].args[1].kind == "unknown"
    assert collected.partial and any(w.startswith("reading a call argument") for w in collected.finish())


def test_runtime_store_faults_are_reported(driver, monkeypatch):
    losses = adapter.Losses()
    monkeypatch.setattr(bn.MLIL, "dest", property(_raise), raising=False)
    found = adapter.runtime_stores(driver.bv, driver.ob, 0x200, losses)
    assert [entry for entry in found if not isinstance(entry, StoreLoss)] == []  # no store is invented
    assert found == [StoreLoss("reading a run-time store failed (RuntimeError: injected failure)")]
    assert losses.partial and any(w.startswith("reading a run-time store") for w in losses.finish())


def test_thunk_check_is_conservative_when_params_fail(driver, monkeypatch):
    fn = driver.bv.get_function_at(driver.thunk)
    (tail,) = list(fn.mlil.instructions)
    monkeypatch.setattr(bn.MLIL, "params", property(_raise), raising=False)
    assert not adapter._is_thunk(fn, tail)


# fault injection: symbols and view facts


class _RaisingSymbol:
    """A symbol whose every attribute read raises."""

    def __getattr__(self, name):
        raise RuntimeError(f"symbol.{name} failed")


def test_one_unreadable_symbol_costs_that_symbol_not_the_scan(driver):
    """Per-element degradation: a symbol whose attributes raise is skipped, counted and reported."""
    bv = driver.bv
    real = bv.get_symbols

    class View(Faulty):
        def get_symbols(self, *args, **kwargs):
            return [_RaisingSymbol()] + list(real(*args, **kwargs)) + [_RaisingSymbol()]

    bn.LOG.clear()
    warnings = []
    targets = adapter.find_api_targets(View(bv), warnings)
    assert targets == adapter.find_api_targets(bv)  # every readable symbol is still found
    # "up to": an unreadable symbol is not known to be a registration API, so "at least" would be a false bound.
    assert warnings == ["2 symbols could not be read and were skipped; up to 2 registration APIs may have "
                        "been missed"]
    assert any(level == "warn" and "reading a symbol failed" in text for level, text, _logger in bn.LOG)
    result = adapter.scan(View(bv))
    # Everything is still found; only a registration that would be UNPAIRED is undetermined, because an unreadable
    # symbol may be the unregistration API that undoes it (a lost site never yields a false UNPAIRED).
    regs, unregs, plans = _signature(adapter.scan(Driver().bv))
    assert any(reg[2] == "unpaired" for reg in regs)
    expected = sorted(reg[:2] + ("undetermined" if reg[2] == "unpaired" else reg[2],) + reg[3:] for reg in regs)
    assert _signature(result) == (expected, unregs, plans)
    assert not result.inventory.unpaired()
    assert all(adapter.SITES_LOST_TEXT in reg.status_reason for reg in result.inventory.registrations
               if reg.status == "undetermined" and "was found" in reg.status_reason)
    assert result.inventory.partial and any("symbols could not be read" in w for w in result.inventory.warnings)


def test_unreadable_view_facts_are_reported_and_defaulted(driver, monkeypatch):
    bv = driver.bv
    losses = adapter.Losses()
    monkeypatch.setattr(bn.BinaryView, "address_size", property(_raise))
    assert adapter._pointer_size(bv, losses) == 8 and not losses.partial  # the architecture still answers
    monkeypatch.setattr(bn.Architecture, "address_size", property(_raise), raising=False)
    assert adapter._pointer_size(bv, losses) == 8 and losses.partial
    monkeypatch.setattr(bn.BinaryView, "endianness", property(_raise))
    assert adapter._little_endian(bv, losses) is True
    warnings = losses.finish()
    assert any(w.startswith("reading the address size of the view (8 bytes is assumed)") for w in warnings)
    assert any(w.startswith("reading the endianness of the view") for w in warnings)
    bn.LOG.clear()
    result = adapter.scan(bv)
    assert result.inventory.partial and any("address size" in w for w in result.inventory.warnings)
    assert any(level == "warn" for level, _text, _logger in bn.LOG)


# thunks forward parameters by position


def _wrapper_view(params, parameters, caller_args):
    """A view with an import, a two-instruction wrapper that tail-calls it and one caller of the wrapper."""
    image = Image()
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat, "__imp_PsSetLoadImageNotifyRoutine"))
    wrapper = bv.add_fake_function(t + 0x100, 0x10)
    wrapper.set_parameters(*parameters)
    wrapper.set_mlil([MLIL("MLIL_TAILCALL", t + 0x100, dest=load(iat), params=list(params), output=[])])
    caller = bv.add_fake_function(t + 0x300, 0x10)
    caller.set_mlil([call(t + 0x300, t + 0x100, *caller_args, dest_op="MLIL_CONST_PTR")])
    return bv, t


def test_a_wrapper_that_moves_a_parameter_is_not_a_thunk():
    """The reviewed repro: RegImg(PVOID unused, routine) { return PsSetLoadImageNotifyRoutine(routine); }."""
    unused, routine = bn.Variable("arg1"), bn.Variable("arg2")
    bv, t = _wrapper_view([MLIL("MLIL_VAR", src=routine)], [unused, routine], [const(0, "MLIL_CONST"), const(0)])
    bv.get_function_at(t + 0x300).set_mlil([call(t + 0x300, t + 0x100, const(0, "MLIL_CONST"), const(t + 0x700),
                                                 dest_op="MLIL_CONST_PTR")])
    sites = adapter.collect_sites(bv).sites
    # Recorded at the wrapper, where the argument is a parameter (unresolved), never the caller's first argument.
    assert [(s.address, s.args[0].kind) for s in sites] == [(t + 0x100, "unknown")]
    inventory = adapter.scan(bv).inventory
    assert not any("is 0x0" in u for reg in inventory.registrations for u in reg.unresolved)


def test_a_thunk_forwards_only_the_arguments_it_passes():
    first, second = bn.Variable("a"), bn.Variable("b")
    routine = 0x140001700
    bv, t = _wrapper_view([MLIL("MLIL_VAR", src=first)], [first, second], [const(routine), const(0x55)])
    (found,) = adapter.collect_sites(bv).sites
    assert found.address == t + 0x300 and found.args == (ArgValue("const", routine),)
    # A wrapper that passes more arguments than it has parameters, or a variable it assigns, is not a thunk.
    local = bn.Variable("local")
    bv, t = _wrapper_view([MLIL("MLIL_VAR", src=first), MLIL("MLIL_VAR", src=local)], [first], [const(0x10)])
    assert [s.address for s in adapter.collect_sites(bv).sites] == [t + 0x100]


def test_a_thunk_chain_forwards_the_fewest_arguments():
    image = Image()
    t = image.text
    iat = image.base + 0x7800
    bv = bn.BinaryView(bytes(image.data), start=image.base, segments=[bn.Segment(t, 0x2000)])
    bv.define_auto_symbol(bn.auto_symbol(bn.SymbolType.ImportAddressSymbol, iat, "PsSetLoadImageNotifyRoutine"))
    a, b, c_ = bn.Variable("a"), bn.Variable("b"), bn.Variable("c")
    inner = bv.add_fake_function(t + 0x100, 0x10)
    inner.set_parameters(a, b)
    inner.set_mlil([MLIL("MLIL_TAILCALL", t + 0x100, dest=load(iat), params=[MLIL("MLIL_VAR", src=a),
                                                                             MLIL("MLIL_VAR", src=b)], output=[])])
    outer = bv.add_fake_function(t + 0x200, 0x10)
    outer.set_parameters(c_)
    outer.set_mlil([call(t + 0x200, t + 0x100, MLIL("MLIL_VAR", src=c_), op="MLIL_TAILCALL",
                         dest_op="MLIL_CONST_PTR")])
    caller = bv.add_fake_function(t + 0x300, 0x10)
    caller.set_mlil([call(t + 0x300, t + 0x200, const(t + 0x700), const(0x99), dest_op="MLIL_CONST_PTR")])
    (found,) = adapter.collect_sites(bv).sites
    assert found.address == t + 0x300 and found.args == (ArgValue("const", t + 0x700),)


def test_parameter_positions_that_cannot_be_read_mean_no_thunk(driver, monkeypatch):
    fn = driver.bv.get_function_at(driver.thunk)
    (tail,) = list(fn.mlil.instructions)
    assert adapter._is_thunk(fn, tail)
    monkeypatch.setattr(bn.Function, "parameter_vars", property(_raise))
    assert not adapter._is_thunk(fn, tail)

    class Unequal:
        def __eq__(self, other):
            raise RuntimeError("cannot compare")

    monkeypatch.setattr(bn.Function, "parameter_vars", property(lambda self: [Unequal()]))
    assert not adapter._is_thunk(fn, tail)


# undo group never aborts the apply


@pytest.mark.parametrize("failing, groups", [
    (("undoable_transaction",), 1),  # falls back to begin/commit, still one group
    (("undoable_transaction", "begin_undo_actions"), 0),  # no group, the edits still run
    (("commit_undo_actions",), 1),  # the transaction is used; commit is never called
])
def test_a_failing_undo_api_degrades_instead_of_aborting(driver, failing, groups):
    view = Faulty(driver.bv, *failing)
    result = adapter.scan(view)
    applied = adapter.apply_results(view, result, adapter.ApplyOptions())
    assert driver.bv.undo_groups == groups
    assert applied.renamed and applied.comments
    if failing[0] == "undoable_transaction":
        assert any("undo" in w and "failed" in w for w in applied.warnings) and bn.LOG and \
            any(level == "warn" and "undo" in text for level, text, *_ in bn.LOG)


def test_a_failing_commit_is_reported_and_an_edit_error_is_not_swallowed(driver):
    class View(Faulty):
        undoable_transaction = None

    view = View(driver.bv, "commit_undo_actions")
    warnings = []
    with adapter._undo_group(view, warnings):
        pass
    assert any("committing an undo group failed" in w for w in warnings)
    with pytest.raises(ValueError):
        with adapter._undo_group(driver.bv, warnings):
            raise ValueError("an edit failed")
    with pytest.raises(ValueError):
        with adapter._undo_group(View(driver.bv), warnings):
            raise ValueError("an edit failed")


def test_a_failed_state_read_never_drops_the_records_of_earlier_scans(driver):
    """A rescan whose metadata read fails keeps the stored state, so Remove Annotations can still undo it."""
    bv = driver.bv
    result = adapter.scan(bv)
    first = adapter.store_state(bv, "T", result, adapter.ApplyResult(names=[(1, "A")], comment_sites=[5],
                                                                     tag_sites=[(1, 5)]))
    view = Faulty(bv, "query_metadata")
    second = adapter.store_state(view, "T", result, adapter.ApplyResult(names=[(2, "B")]))
    assert second["names"] == [[2, "B"]]  # the payload of this scan is returned for display
    assert adapter.stored_state(bv)["names"] == first["names"] == [[1, "A"]]
    assert adapter.stored_state(bv)["comment_sites"] == [5] and adapter.stored_state(bv)["tag_sites"] == [[1, 5]]
    assert any(level == "warn" and "could not read the stored state of earlier scans (query_metadata failed)" in text
               and "1 names" in text for level, text, _logger in bn.LOG)
    assert adapter.remove_annotations(view) == (0, 0, 0)
    assert any(level == "warn" and "could not read the stored state (query_metadata failed)" in text
               for level, text, _logger in bn.LOG)
    assert adapter.stored_state(bv)["names"] == [[1, "A"]]  # still there for a later Remove Annotations
    empty = bn.BinaryView(b"")  # nothing stored: KeyError is absence, not a failure
    before = len(bn.LOG)
    adapter.store_state(empty, "T", result, None)
    assert adapter.stored_state(empty) is not None
    assert not any("could not read the stored state" in text for _level, text, _logger in bn.LOG[before:])


# value resolution never swallows a failure


def _scan_logged(view):
    bn.LOG.clear()
    inventory = adapter.scan(view).inventory
    return inventory, [text for level, text, _logger in bn.LOG if level == "warn"]


def test_failed_variable_definitions_are_reported_issue_repro(driver, monkeypatch):
    """The inspection repro: a raising get_var_definitions turned paired into undetermined with no warning."""
    monkeypatch.setattr(bn.MediumLevelILFunction, "get_var_definitions", _raise)
    inventory, warned = _scan_logged(driver.bv)
    assert inventory.partial
    assert any(w.startswith("reading the definitions of an IL variable failed") for w in inventory.warnings)
    assert any("reading the definitions of an IL variable" in text for text in warned)


def test_failed_thunk_parameters_are_reported_issue_repro(driver, monkeypatch):
    """The inspection repro: a raising parameter_vars moved a call to its thunk and lost its callback silently."""
    monkeypatch.setattr(bn.Function, "parameter_vars", property(_raise))
    inventory, warned = _scan_logged(driver.bv)
    assert inventory.partial
    assert any(w.startswith("reading the parameters of a possible jump thunk failed") for w in inventory.warnings)
    assert any("jump thunk" in text for text in warned)


def test_failed_possible_values_are_reported(driver, monkeypatch):
    monkeypatch.setattr(bn.MLIL, "value", property(_raise), raising=False)
    collected = adapter.collect_sites(driver.bv)
    assert collected.partial
    assert any(w.startswith("reading the possible value of an IL expression") for w in collected.finish())


def test_failures_outside_a_scan_are_logged_and_scans_do_not_leak_their_losses(driver, monkeypatch):
    adapter.scan(driver.bv)
    assert adapter._ACTIVE_LOSSES.get() is None  # the scan's sink is gone once it returns
    monkeypatch.setattr(bn.MediumLevelILFunction, "get_var_definitions", _raise)
    bn.LOG.clear()
    assert adapter._single_definition(bn.MLIL("MLIL_VAR", src=bn.Variable("x"),
                                              function=bn.MediumLevelILFunction(None, []))) is None
    assert bn.LOG and bn.LOG[-1][0] == "warn"
    losses = adapter.Losses()
    with adapter._collecting(losses):
        adapter._is_parameter(bn.MLIL("MLIL_VAR", src=bn.Variable("x"), function=bn.MediumLevelILFunction(None, [])))
    assert losses.partial and adapter._ACTIVE_LOSSES.get() is None


def test_unreadable_symbol_names_are_reported():
    class Nameless:
        @property
        def raw_name(self):
            raise RuntimeError("no raw name")

        @property
        def name(self):
            raise RuntimeError("no name")

    losses = adapter.Losses()
    with adapter._collecting(losses):
        assert adapter._symbol_name(Nameless()) == ""
    assert losses.partial and losses.finish()[0].startswith("reading a symbol name failed")


#: Handlers in the adapter that do not report through ``_failed``/``Losses``, each with the reason.
_UNREPORTED_HANDLERS = {
    "ui_enabled": "a UI probe; False is the safe answer and nothing is read from the view",
    "_result_slot": "IndexError only: the end of the function, not a failed read",
    "_pointer_size": "the error is kept and reported after the loop when no size was read",
    "_symbol_name": "the error is kept and reported after the loop when no name was read",
    "_not_executable": "apply step: the failed read is returned as the apply warning the caller adds",
    "_apply_type": "apply step: the failure is added to the apply warnings",
    "_function_at": "apply step: a function that cannot be found is reported by the caller",
    "_containing_function": "apply step: a function that cannot be found is reported by the caller",
    "remove_annotations": "removal step: the failed entry stays in the stored state",
    "_owners": "removal step: an unreadable owner keeps the entry in the stored state",
    "_read_state": "stored state is tolerant of corrupt data by design",
}


def test_every_scan_exception_handler_reports_its_failure():
    """Property: an ``except`` in the adapter reports (``_failed``, a ``Losses`` method, a warning, a log) or re-raises.

    New silent handlers fail here; the few deliberate ones are listed with their reason.
    """
    import ast
    import inspect

    reporting = {"_failed", "failed", "lost", "log", "cap", "append"}
    tree = ast.parse(inspect.getsource(adapter))
    silent = set()
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for handler in ast.walk(function):
            if not isinstance(handler, ast.ExceptHandler):
                continue
            nodes = [n for statement in handler.body for n in ast.walk(statement)]
            calls = {getattr(n.func, "id", None) or getattr(n.func, "attr", None)
                     for n in nodes if isinstance(n, ast.Call)}
            if not (calls & reporting or any(isinstance(n, ast.Raise) for n in nodes)):
                silent.add(function.name)
    assert silent <= set(_UNREPORTED_HANDLERS), sorted(silent - set(_UNREPORTED_HANDLERS))
