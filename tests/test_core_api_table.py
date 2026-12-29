"""The API table: every entry's argument layout, lookups and prototypes."""

from __future__ import annotations

import pytest

from kernel_callback_inventory.core.api_table import (API_SPECS, ROLES, api_names, canonical_api, prototype, role,
                                                      spec_for)

# name: (action, group, callback_arg, role, struct_arg, remove_arg, handle_arg, record_arg, identity)
EXPECTED = {
    "PsSetCreateProcessNotifyRoutine": ("register", "process", 0, "process_notify", None, 1, None, None, None),
    "PsSetCreateProcessNotifyRoutineEx": ("register", "process", 0, "process_notify_ex", None, 1, None, None, None),
    "PsSetCreateProcessNotifyRoutineEx2": ("register", "process", 1, "process_notify_ex", None, 2, None, None, None),
    "PsSetCreateThreadNotifyRoutine": ("register", "thread", 0, "thread_notify", None, None, None, None, None),
    "PsSetCreateThreadNotifyRoutineEx": ("register", "thread", 1, "thread_notify", None, None, None, None, None),
    "PsRemoveCreateThreadNotifyRoutine": ("unregister", "thread", None, None, None, None, None, None, "routine"),
    "PsSetLoadImageNotifyRoutine": ("register", "image", 0, "image_notify", None, None, None, None, None),
    "PsSetLoadImageNotifyRoutineEx": ("register", "image", 0, "image_notify", None, None, None, None, None),
    "PsRemoveLoadImageNotifyRoutine": ("unregister", "image", None, None, None, None, None, None, "routine"),
    "ObRegisterCallbacks": ("register", "object", None, None, 0, None, 1, None, None),
    "ObUnRegisterCallbacks": ("unregister", "object", None, None, None, None, None, None, "slot"),
    "CmRegisterCallback": ("register", "registry", 0, "registry_callback", None, None, 2, None, None),
    "CmRegisterCallbackEx": ("register", "registry", 0, "registry_callback", None, None, 4, None, None),
    "CmUnRegisterCallback": ("unregister", "registry", None, None, None, None, None, None, "slot"),
    "FltRegisterFilter": ("register", "minifilter", None, None, 1, None, 2, None, None),
    "FltUnregisterFilter": ("unregister", "minifilter", None, None, None, None, None, None, "slot"),
    "FwpsCalloutRegister0": ("register", "wfp", None, None, 1, None, 2, None, None),
    "FwpsCalloutRegister1": ("register", "wfp", None, None, 1, None, 2, None, None),
    "FwpsCalloutRegister2": ("register", "wfp", None, None, 1, None, 2, None, None),
    "FwpsCalloutRegister3": ("register", "wfp", None, None, 1, None, 2, None, None),
    "FwpsCalloutUnregisterById0": ("unregister", "wfp", None, None, None, None, None, None, "slot"),
    "FwpsCalloutUnregisterByKey0": ("unregister", "wfp", None, None, None, None, None, None, "guid"),
    "KeRegisterBugCheckCallback": ("register", "bugcheck", 1, "bugcheck_callback", None, None, None, 0, None),
    "KeDeregisterBugCheckCallback": ("unregister", "bugcheck", None, None, None, None, None, None, "record"),
    "KeRegisterBugCheckReasonCallback": ("register", "bugcheck_reason", 1, "bugcheck_reason_callback", None, None,
                                         None, 0, None),
    "KeDeregisterBugCheckReasonCallback": ("unregister", "bugcheck_reason", None, None, None, None, None, None,
                                           "record"),
    "PoRegisterPowerSettingCallback": ("register", "power_setting", 2, "power_setting_callback", None, None, 4, None,
                                       None),
    "PoUnregisterPowerSettingCallback": ("unregister", "power_setting", None, None, None, None, None, None, "slot"),
    "ExRegisterCallback": ("register", "ex_callback", 1, "ex_callback", None, None, None, None, None),
    "ExUnregisterCallback": ("unregister", "ex_callback", None, None, None, None, None, None, "slot"),
    "ExCreateCallback": ("aux", "ex_callback", None, None, None, None, None, None, None),
    "RtlInitUnicodeString": ("aux", "strings", None, None, None, None, None, None, None),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_every_api_entry(name):
    spec = spec_for(name)
    assert spec is not None and spec.name == name
    assert (spec.action, spec.group, spec.callback_arg, spec.role, spec.struct_arg, spec.remove_arg, spec.handle_arg,
            spec.record_arg, spec.identity) == EXPECTED[name]
    if spec.role is not None:
        assert spec.role in ROLES


def test_the_table_has_no_extra_entries_and_every_group_can_be_undone():
    assert set(api_names()) == set(EXPECTED)
    groups = {spec.group for spec in API_SPECS if spec.action == "register"}
    undo = {spec.group for spec in API_SPECS if spec.action == "unregister"} | {"process"}
    assert groups <= undo
    for spec in API_SPECS:
        if spec.action == "register":
            assert spec.unregister_with, spec.name
    assert spec_for("FwpsCalloutRegister2").wfp_version == 2
    assert spec_for("ExRegisterCallback").handle_from_result


def test_lookup_and_decorations():
    assert spec_for("obregistercallbacks").name == "ObRegisterCallbacks"
    assert spec_for(None) is None and spec_for("Nope") is None  # type: ignore[arg-type]
    assert canonical_api("__imp_FltRegisterFilter") == "FltRegisterFilter"
    assert canonical_api("__imp__PsSetLoadImageNotifyRoutine@4") == "PsSetLoadImageNotifyRoutine"
    assert canonical_api("__imp_FltRegisterFilter", decorated=False) is None
    assert canonical_api("FltRegisterFilter", decorated=False) == "FltRegisterFilter"
    assert canonical_api("") is None and canonical_api(5) is None


def test_prototypes():
    assert prototype("process_notify", "ProcessNotify_1") == \
        "void ProcessNotify_1(HANDLE ParentId, HANDLE ProcessId, BOOLEAN Create)"
    assert prototype("process_notify", "f", typed=False) == "void f(void* ParentId, void* ProcessId, uint8_t Create)"
    assert prototype("flt_pre", "f", calling_convention="__stdcall").startswith("FLT_PREOP_CALLBACK_STATUS __stdcall f(")
    assert prototype("registry_callback", "f", typed=False).startswith("int32_t f(")
    for name, spec in ROLES.items():
        typed = prototype(name, "f")
        plain = prototype(name, "f", typed=False)
        assert typed.count(",") == plain.count(",") == len(spec.params) - 1, name
        assert spec.stem and spec.title
    with pytest.raises(ValueError):
        role("nope")
    with pytest.raises(ValueError):
        prototype("ex_callback", "bad name")
    with pytest.raises(ValueError):
        prototype("ex_callback", "")
