"""End-to-end analysis of synthetic call sites over a synthetic image."""

from __future__ import annotations

import pytest

from builders import STACK, UNK, Image, c, flt_registration, guid_bytes, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory.core import inventory as inventory_module
from kernel_callback_inventory.core.inventory import MAX_SITES, analyze
from kernel_callback_inventory.core.model import CallSite


def by_api(result, api):
    return [r for r in result.registrations if r.site.api == api]


def test_minifilter_with_unload():
    image = Image()
    t = image.text
    flt_registration(image, image.rdata, callbacks={"flt_unload": t + 0x100},
                     operations=[(0, 0, t + 0x200, t + 0x300)])
    result = analyze([site("FltRegisterFilter", t + 0x10, UNK, c(image.rdata), c(image.data_section)),
                      site("FltUnregisterFilter", t + 0x20, ld(image.data_section))], image.memory())
    (reg,) = result.registrations
    assert reg.status == "paired" and reg.details["Version"] == "0x0203"
    assert [(cb.role, cb.address, cb.detail) for cb in reg.callbacks] == [
        ("flt_unload", t + 0x100, ""), ("flt_pre", t + 0x200, "IRP_MJ_CREATE"), ("flt_post", t + 0x300, "IRP_MJ_CREATE")]
    assert result.unregistrations[0].matched and not result.partial


def test_object_callbacks_with_runtime_object_type_and_stack_handle():
    image = Image()
    t = image.text
    ob_registration(image, image.data_section, operations=[(0, 1, t + 0x10, 0)])
    image.stores.append((image.data_section + 0x100, 8, ld(0x140003F00)))
    result = analyze([site("ObRegisterCallbacks", t, c(image.data_section), STACK)], image.memory(),
                     {0x140003F00: "__imp_PsProcessType"}.get)
    (reg,) = result.registrations
    assert reg.details["Operations"][0]["ObjectType"] == "PsProcessType"
    assert reg.callbacks[0].detail == "PsProcessType: OB_OPERATION_HANDLE_CREATE"
    assert any("stack variable" in n for n in reg.notes) and reg.status == "unpaired"


def test_object_type_set_at_run_time_but_unresolved():
    image = Image()
    t = image.text
    ob_registration(image, image.data_section, operations=[(0, 1, 0, 0)])
    image.stores += [(image.data_section + 0x100, 8, UNK), (image.data_section + 0x110, 8, ld(0x140005800)),
                     (image.data_section + 0x118, 8, UNK)]
    result = analyze([site("ObRegisterCallbacks", t, c(image.data_section), c(image.data_section + 0x900))],
                     image.memory())
    (reg,) = result.registrations
    assert reg.details["Operations"][0]["ObjectType"] == "set at run time"
    assert any("from the global at 0x140005800" in u for u in reg.unresolved)
    assert any("from an unresolved value" in u for u in reg.unresolved)


def test_structure_pointer_kinds():
    image = Image()
    result = analyze([site("FltRegisterFilter", 0x10, UNK, STACK, c(1)),
                      site("FltRegisterFilter", 0x20, UNK, ld(0x5000), c(1)),
                      site("FltRegisterFilter", 0x30, UNK, UNK, c(1)),
                      site("FwpsCalloutRegister1", 0x40, UNK, STACK, c(1))], image.memory())
    texts = [" ".join(r.unresolved) for r in result.registrations]
    assert "built on the stack" in texts[0] and "loaded from the global at 0x5000" in texts[1]
    assert "not resolved" in texts[2] and "FWPS_CALLOUT1 is built on the stack" in texts[3]


def test_decode_failures_are_kept_on_the_registration():
    image = Image()
    image.u16(image.rdata + 2, 0x0100)
    result = analyze([site("FltRegisterFilter", 0x10, UNK, c(image.rdata), c(1)),
                      site("ObRegisterCallbacks", 0x20, c(image.rdata + 0x400), c(2))], None)
    assert all("no image bytes" in " ".join(r.unresolved) for r in result.registrations)
    result = analyze([site("FltRegisterFilter", 0x10, UNK, c(image.rdata), c(1))], image.memory())
    assert "FLT_REGISTRATION not decoded" in result.registrations[0].unresolved[0]


def test_read_budget_marks_partial():
    image = Image()
    flt_registration(image, image.rdata)
    result = analyze([site("FltRegisterFilter", 0x10, UNK, c(image.rdata), c(1))], image.memory(budget=4))
    assert result.partial and any("budget" in w for w in result.warnings)


def test_process_notify_variants_and_remove_flags():
    t = Image().text
    result = analyze([
        site("PsSetCreateProcessNotifyRoutine", 0x10, c(t + 0x100), c(0)),
        site("PsSetCreateProcessNotifyRoutine", 0x20, c(t + 0x100), c(1)),
        site("PsSetCreateProcessNotifyRoutineEx2", 0x30, c(0), c(t + 0x200), c(0)),
        site("PsSetCreateProcessNotifyRoutineEx2", 0x40, c(0), c(t + 0x200), UNK),
        site("PsSetCreateProcessNotifyRoutineEx", 0x50, ld(0x5000), c(0)),
        site("PsSetCreateProcessNotifyRoutineEx", 0x60, UNK, c(1)),
    ])
    regs = result.registrations
    assert [r.site.address for r in regs] == [0x10, 0x30, 0x40, 0x50]
    assert regs[0].status == "paired" and regs[1].details["NotifyType"] == "PsCreateProcessNotifySubsystems"
    assert regs[1].status == "undetermined" and not regs[2].remove_flag_resolved
    assert "argument is [0x5000]" in regs[3].unresolved[0]
    assert result.unregistrations[1].identity is None and "routine argument" in result.unregistrations[1].notes[0]


def test_thread_image_registry_bugcheck_power():
    image = Image()
    t = image.text
    image.unicode_string(image.rdata, "385100", image.rdata + 0x40)
    image.put(image.rdata + 0x100, b"MyDriver\x00")
    image.put(image.rdata + 0x200, guid_bytes("{6FE69556-704A-47A0-8F24-C28D936FDA47}"))
    d = image.data_section
    result = analyze([
        site("PsSetCreateThreadNotifyRoutineEx", 0x10, c(1), c(t + 0x10)),
        site("PsRemoveCreateThreadNotifyRoutine", 0x11, c(t + 0x10)),
        site("PsSetLoadImageNotifyRoutineEx", 0x20, c(t + 0x20), c(1)),
        site("CmRegisterCallbackEx", 0x30, c(t + 0x30), c(image.rdata), UNK, c(0), c(d)),
        site("CmUnRegisterCallback", 0x31, ld(d)),
        site("CmRegisterCallback", 0x32, c(t + 0x32), c(0), STACK),
        site("KeRegisterBugCheckCallback", 0x40, c(d + 0x10), c(t + 0x40), UNK, UNK, c(image.rdata + 0x100)),
        site("KeDeregisterBugCheckCallback", 0x41, c(d + 0x10)),
        site("KeRegisterBugCheckReasonCallback", 0x50, ld(d + 0x40), c(t + 0x50), c(3), c(image.rdata + 0x100)),
        site("KeDeregisterBugCheckReasonCallback", 0x51, ld(d + 0x40)),
        site("KeRegisterBugCheckReasonCallback", 0x52, c(d + 0x80), c(t + 0x52), c(99), c(image.rdata + 0x7FF8)),
        site("PoRegisterPowerSettingCallback", 0x60, UNK, c(image.rdata + 0x200), c(t + 0x60), c(0), c(d + 0x20)),
        site("PoUnregisterPowerSettingCallback", 0x61, ld(d + 0x20)),
    ], image.memory())
    regs = {r.site.address: r for r in result.registrations}
    assert regs[0x10].status == "paired" and regs[0x10].details["NotifyType"] == "PsCreateThreadNotifySubsystems"
    assert regs[0x20].status == "unpaired" and regs[0x20].details["Flags"] == "0x1"
    assert regs[0x30].details["Altitude"] == "385100" and regs[0x30].status == "paired"
    assert regs[0x32].status == "undetermined" and any("stack variable" in n for n in regs[0x32].notes)
    assert regs[0x40].details["Component"] == "MyDriver" and regs[0x40].status == "paired"
    assert regs[0x50].details["Reason"] == "KbCallbackDumpIo" and regs[0x50].status == "paired"
    # An unreadable component name is "unresolved", never the pointer shown as if it were the name.
    assert regs[0x52].details["Reason"] == "0x63" and regs[0x52].details["Component"] == "unresolved"
    assert any("Component not readable" in n and "0x14000aff8" in n for n in regs[0x52].notes)
    assert regs[0x60].details["SettingGuid"] == "{6FE69556-704A-47A0-8F24-C28D936FDA47}"
    assert regs[0x60].status == "paired"


def test_wfp_registration_and_both_unregistration_forms():
    image = Image()
    t = image.text
    key = "{AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE}"
    wfp_callout(image, image.rdata, key=key, classify=t + 0x10, notify=t + 0x20, flow_delete=t + 0x30)
    image.put(image.rdata + 0x400, guid_bytes(key))
    result = analyze([
        site("FwpsCalloutRegister2", 0x10, UNK, c(image.rdata), STACK),
        site("FwpsCalloutUnregisterByKey0", 0x20, c(image.rdata + 0x400)),
        site("FwpsCalloutUnregisterById0", 0x30, UNK),
        site("FwpsCalloutUnregisterByKey0", 0x40, c(image.base + 0x7FF8)),
    ], image.memory())
    (reg,) = result.registrations
    assert reg.status == "paired" and reg.details["calloutKey"] == key
    assert [cb.role for cb in reg.callbacks] == ["wfp_classify2", "wfp_notify2", "wfp_flow_delete"]
    assert result.unregistrations[1].identity is None and result.unregistrations[2].identity is None


def test_ex_callback_with_object_names():
    image = Image()
    t = image.text
    d = image.data_section
    attributes = image.rdata
    image.u32(attributes, 48)
    image.ptr(attributes + 16, image.rdata + 0x80)
    image.unicode_string(image.rdata + 0x80, "\\Callback\\PowerState", image.rdata + 0x100)
    image.utf16z(image.rdata + 0x300, "\\Callback\\SetSystemTime")
    image.utf16z(image.rdata + 0x380, "\\Device\\Other")
    sites = [
        site("ExCreateCallback", 0x10, c(d), c(attributes), c(0), c(1)),
        site("ExRegisterCallback", 0x11, ld(d), c(t + 0x10), c(0), result_slot=d + 0x8),
        site("ExUnregisterCallback", 0x12, ld(d + 0x8)),
        site("RtlInitUnicodeString", 0x20, STACK, c(image.rdata + 0x300), start=0x140002000),
        site("RtlInitUnicodeString", 0x21, STACK, c(image.rdata + 0x380), start=0x140002000),
        site("RtlInitUnicodeString", 0x22, STACK, UNK, start=0x140002000),
        site("ExCreateCallback", 0x23, c(d + 0x10), STACK, c(0), c(1), start=0x140002000),
        site("ExRegisterCallback", 0x24, ld(d + 0x10), c(t + 0x20), c(0), start=0x140002000),
        site("ExCreateCallback", 0x30, STACK, STACK, start=0x140003000),
        site("ExRegisterCallback", 0x31, ld(d + 0x50), c(t + 0x30), c(0)),
        site("ExRegisterCallback", 0x32, UNK, c(t + 0x40), c(0)),
    ]
    result = analyze(sites, image.memory())
    regs = {r.site.address: r for r in result.registrations}
    assert regs[0x11].details["CallbackObject"] == "\\Callback\\PowerState" and regs[0x11].status == "paired"
    assert regs[0x24].details["CallbackObject"] == "\\Callback\\SetSystemTime (guessed)"
    assert any("not stored to a global" in n for n in regs[0x24].notes)
    assert regs[0x31].details["CallbackObject"] == "[0x140005050] (name not resolved)"
    assert "CallbackObject" not in regs[0x32].details
    names = [(o["site"], o["name"], o["guessed"]) for o in result.callback_objects]
    assert names == [(0x10, "\\Callback\\PowerState", False), (0x23, "\\Callback\\SetSystemTime", True),
                     (0x30, None, False)]


def test_unknown_apis_caps_and_cancellation(monkeypatch):
    result = analyze([CallSite("NotAnApi", 0x10)])
    assert result.empty and "not a known API" in result.warnings[0]
    with pytest.raises(TypeError):
        analyze([object()])  # type: ignore[list-item]
    monkeypatch.setattr(inventory_module, "MAX_SITES", 2)
    many = [site("PsSetLoadImageNotifyRoutine", 0x10 + i, c(0x1000 + i)) for i in range(5)]
    result = analyze(many)
    assert result.partial and len(result.registrations) == 2 and "at least 5" in result.warnings[0]
    calls = []
    result = inventory_module.analyze(many[:2], cancelled=lambda: calls.append(1) or True)
    assert result.partial and result.registrations == [] and "cancelled" in result.warnings[0]
    assert MAX_SITES >= 10_000


# data losses reach the report


def test_decoder_caps_and_truncated_arrays_are_warnings_and_partial():
    from kernel_callback_inventory.core.flt_decode import MAX_FLT_OPERATIONS
    from kernel_callback_inventory.core.ob_decode import MAX_OB_OPERATIONS

    image = Image()
    t = image.text
    ob_registration(image, image.data_section, operations=[(0, 1, t + 0x10, 0)])
    image.u16(image.data_section + 2, 100)
    result = analyze([site("ObRegisterCallbacks", 0x10, c(image.data_section), c(image.data_section + 0x900))],
                     image.memory())
    assert 100 > MAX_OB_OPERATIONS
    assert result.partial and any("OperationRegistrationCount 100 exceeds" in w for w in result.warnings)
    assert any("exceeds" in n for n in result.registrations[0].notes)  # still on the registration too
    image = Image()
    many = [(3, 0, t + 0x10, 0)] * (MAX_FLT_OPERATIONS + 1)
    flt_registration(image, image.rdata, operations=many, terminate=False, ops_address=image.base + 0x5000)
    result = analyze([site("FltRegisterFilter", 0x20, UNK, c(image.rdata), c(1))], image.memory())
    assert result.partial and any("FltRegisterFilter at 0x20" in w and "IRP_MJ_OPERATION_END" in w
                                  for w in result.warnings)


def test_unreadable_structures_and_strings_are_warnings():
    image = Image()
    result = analyze([site("FltRegisterFilter", 0x10, UNK, c(image.base + 0x7FFC), c(1))], image.memory())
    assert result.partial and "not decoded" in result.warnings[0]
    result = analyze([site("CmRegisterCallbackEx", 0x30, c(image.text), c(image.base + 0x7FFC), UNK, c(0), c(1)),
                      site("FwpsCalloutUnregisterByKey0", 0x40, c(image.base + 0x7FF8)),
                      site("ExCreateCallback", 0x50, c(image.data_section), c(image.base + 0x7FF0), c(0), c(1))],
                     image.memory())
    assert result.partial
    assert any("CmRegisterCallbackEx at 0x30: Altitude not readable" in w for w in result.warnings)
    assert any("FwpsCalloutUnregisterByKey0 at 0x40: calloutKey not readable" in w for w in result.warnings)
    assert any("ExCreateCallback at 0x50" in w for w in result.warnings)
    assert any("Altitude not readable" in n for n in result.registrations[0].notes)
    assert any("calloutKey not readable" in n for n in result.unregistrations[0].notes)


def test_run_time_store_losses_are_warnings(monkeypatch):
    from kernel_callback_inventory.core import memory as memory_module
    from kernel_callback_inventory.core.memory import Memory

    image = Image()
    t = image.text
    ob_registration(image, image.data_section, operations=[(0, 1, t + 0x10, 0)])
    image.stores.append((image.data_section + 0x100, 8, ld(0x140003F00)))
    sites = [site("ObRegisterCallbacks", 0x10, c(image.data_section), c(image.data_section + 0x900))]

    def failing(address, length):
        raise RuntimeError("no stores")

    broken = Memory(image.read, stores=failing)
    result = analyze(sites, broken)
    assert result.partial and any("could not be read (no stores)" in w for w in result.warnings)
    monkeypatch.setattr(memory_module, "MAX_STORES", 0)
    result = analyze(sites, image.memory())
    assert result.partial and any("only the first 0 were used" in w for w in result.warnings)
    assert result.registrations[0].details["Operations"][0]["ObjectType"] == "unresolved"


def test_site_cap_counts_only_known_apis(monkeypatch):
    monkeypatch.setattr(inventory_module, "MAX_SITES", 2)
    sites = [site("PsSetLoadImageNotifyRoutine", 0x10 + i, c(0x1000 + i)) for i in range(2)]
    sites += [CallSite("NotAnApi", 0x100 + i) for i in range(40)]
    result = analyze(sites)
    assert not result.partial and len(result.registrations) == 2
    assert not any("only the first" in w for w in result.warnings)
    unknown = [w for w in result.warnings if "not a known API" in w]
    assert len(unknown) == inventory_module._UNKNOWN_LISTED
    assert any("40 call sites of unknown APIs were ignored" in w for w in result.warnings)


def test_cancellation_reaches_callback_objects_and_pairing():
    creates = [site("ExCreateCallback", 0x10 + i, c(0x5000 + 8 * i), STACK) for i in range(3)]
    result = analyze(creates, Image().memory(), cancelled=lambda: True)
    assert result.partial and result.callback_objects == [] and "cancelled" in result.warnings[-1]
    calls = []
    many = [site("PsSetLoadImageNotifyRoutine", 0x10 + i, c(0x1000 + i)) for i in range(3)]
    # The site loop polls once (index 0); the next poll is the pairing's first: cancel there.
    result = analyze(many, cancelled=lambda: calls.append(1) or len(calls) > 1)
    assert result.partial and len(result.registrations) == 3
    assert all("cancelled before this registration was paired" in r.status_reason for r in result.registrations)
    assert "cancelled after 3 of 3" in result.warnings[-1]


@pytest.mark.parametrize("arg", [ld(0x140005000), STACK, UNK, "const-without-memory"])
@pytest.mark.parametrize("api,args,label", [
    ("CmRegisterCallbackEx", lambda t, d, a: (c(t + 0x600), a, UNK, c(0), c(d)), "Altitude"),
    ("KeRegisterBugCheckCallback", lambda t, d, a: (c(d + 0x10), c(t + 0x40), UNK, UNK, a), "Component"),
    ("KeRegisterBugCheckReasonCallback", lambda t, d, a: (c(d + 0x40), c(t + 0x50), c(3), a), "Component"),
    ("PoRegisterPowerSettingCallback", lambda t, d, a: (UNK, a, c(t + 0x60), UNK, c(d)), "SettingGuid"),
])
def test_a_text_label_never_holds_the_raw_argument(api, args, label, arg):
    """Property: Altitude, Component and SettingGuid hold a read text or "unresolved", never a pointer."""
    image = Image()
    t, d = image.text, image.data_section
    memory = image.memory()
    if arg == "const-without-memory":
        arg, memory = c(image.rdata), None
    (reg,) = analyze([site(api, 0x30, *args(t, d, arg))], memory).registrations
    assert reg.details[label] == "unresolved", reg.details
    assert any(n.startswith(f"{label}: the argument is {arg.describe()}") for n in reg.notes), reg.notes


def test_an_altitude_loaded_from_a_global_is_unresolved_issue_repro():
    image = Image()
    t, ds = image.text, image.data_section
    (reg,) = analyze([site("CmRegisterCallbackEx", t, c(t + 0x600), ld(0x140005000), UNK, c(0), c(ds))],
                     image.memory()).registrations
    assert reg.details["Altitude"] == "unresolved"
    assert "[0x140005000]" not in str(reg.details["Altitude"])
