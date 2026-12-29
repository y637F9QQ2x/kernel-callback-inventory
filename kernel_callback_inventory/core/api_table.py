"""The registration and unregistration APIs, and the callback roles with their WDK prototypes.

Argument indexes, structure arguments and prototypes follow the public Windows
Driver Kit headers (``ntddk.h``, ``wdm.h``, ``fltkernel.h``, ``fwpsk.h``) and
their documentation.  Indexes are 0-based positions in the call's parameter list.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional, Tuple

from .ntstructs import clean_import_name

__all__ = [
    "API_SPECS",
    "ROLES",
    "ApiSpec",
    "RoleSpec",
    "api_names",
    "canonical_api",
    "prototype",
    "role",
    "spec_for",
]


@dataclass(frozen=True)
class ApiSpec:
    """How to read one API's call site.

    ``action`` is ``register``, ``unregister`` or ``aux`` (data used to label other records).
    ``group`` joins registrations with their unregistrations.  ``identity`` says how an
    unregistration names what it removes: ``routine`` (the callback address, argument 0),
    ``slot`` (a handle/cookie/id loaded from a global, argument 0), ``record`` (a callback
    record address, argument 0) or ``guid`` (a pointer to a GUID key, argument 0).
    """

    name: str
    action: str
    group: str
    kind: str
    callback_arg: Optional[int] = None
    role: Optional[str] = None
    struct_arg: Optional[int] = None
    struct_kind: Optional[str] = None
    remove_arg: Optional[int] = None
    handle_arg: Optional[int] = None
    handle_from_result: bool = False
    record_arg: Optional[int] = None
    identity: Optional[str] = None
    wfp_version: Optional[int] = None
    extra: Tuple[Tuple[str, int], ...] = ()
    unregister_with: Tuple[str, ...] = ()


def _reg(name: str, group: str, kind: str, **fields) -> ApiSpec:
    return ApiSpec(name=name, action="register", group=group, kind=kind, **fields)


def _unreg(name: str, group: str, identity: str) -> ApiSpec:
    return ApiSpec(name=name, action="unregister", group=group, kind=group, identity=identity)


API_SPECS: Tuple[ApiSpec, ...] = (
    # Process creation: one routine, removed through the same API with Remove = TRUE.
    _reg("PsSetCreateProcessNotifyRoutine", "process", "process_notify", callback_arg=0, role="process_notify",
         remove_arg=1, unregister_with=("PsSetCreateProcessNotifyRoutine (Remove = TRUE)",)),
    _reg("PsSetCreateProcessNotifyRoutineEx", "process", "process_notify", callback_arg=0, role="process_notify_ex",
         remove_arg=1, unregister_with=("PsSetCreateProcessNotifyRoutineEx (Remove = TRUE)",)),
    _reg("PsSetCreateProcessNotifyRoutineEx2", "process", "process_notify", callback_arg=1,
         role="process_notify_ex", remove_arg=2, extra=(("NotifyType", 0),),
         unregister_with=("PsSetCreateProcessNotifyRoutineEx2 (Remove = TRUE)",)),
    # Thread creation.
    _reg("PsSetCreateThreadNotifyRoutine", "thread", "thread_notify", callback_arg=0, role="thread_notify",
         unregister_with=("PsRemoveCreateThreadNotifyRoutine",)),
    _reg("PsSetCreateThreadNotifyRoutineEx", "thread", "thread_notify", callback_arg=1, role="thread_notify",
         extra=(("NotifyType", 0),), unregister_with=("PsRemoveCreateThreadNotifyRoutine",)),
    _unreg("PsRemoveCreateThreadNotifyRoutine", "thread", "routine"),
    # Image load.
    _reg("PsSetLoadImageNotifyRoutine", "image", "image_notify", callback_arg=0, role="image_notify",
         unregister_with=("PsRemoveLoadImageNotifyRoutine",)),
    _reg("PsSetLoadImageNotifyRoutineEx", "image", "image_notify", callback_arg=0, role="image_notify",
         extra=(("Flags", 1),), unregister_with=("PsRemoveLoadImageNotifyRoutine",)),
    _unreg("PsRemoveLoadImageNotifyRoutine", "image", "routine"),
    # Object manager handle operations.
    _reg("ObRegisterCallbacks", "object", "object_callbacks", struct_arg=0, struct_kind="ob", handle_arg=1,
         unregister_with=("ObUnRegisterCallbacks",)),
    _unreg("ObUnRegisterCallbacks", "object", "slot"),
    # Configuration manager (registry).
    _reg("CmRegisterCallback", "registry", "registry_callback", callback_arg=0, role="registry_callback",
         handle_arg=2, extra=(("Context", 1),), unregister_with=("CmUnRegisterCallback",)),
    _reg("CmRegisterCallbackEx", "registry", "registry_callback", callback_arg=0, role="registry_callback",
         handle_arg=4, extra=(("Altitude", 1), ("Context", 3)), unregister_with=("CmUnRegisterCallback",)),
    _unreg("CmUnRegisterCallback", "registry", "slot"),
    # Filter manager.
    _reg("FltRegisterFilter", "minifilter", "minifilter", struct_arg=1, struct_kind="flt", handle_arg=2,
         unregister_with=("FltUnregisterFilter",)),
    _unreg("FltUnregisterFilter", "minifilter", "slot"),
    # Windows Filtering Platform callouts.
    _reg("FwpsCalloutRegister0", "wfp", "wfp_callout", struct_arg=1, struct_kind="wfp", handle_arg=2, wfp_version=0,
         unregister_with=("FwpsCalloutUnregisterById0", "FwpsCalloutUnregisterByKey0")),
    _reg("FwpsCalloutRegister1", "wfp", "wfp_callout", struct_arg=1, struct_kind="wfp", handle_arg=2, wfp_version=1,
         unregister_with=("FwpsCalloutUnregisterById0", "FwpsCalloutUnregisterByKey0")),
    _reg("FwpsCalloutRegister2", "wfp", "wfp_callout", struct_arg=1, struct_kind="wfp", handle_arg=2, wfp_version=2,
         unregister_with=("FwpsCalloutUnregisterById0", "FwpsCalloutUnregisterByKey0")),
    _reg("FwpsCalloutRegister3", "wfp", "wfp_callout", struct_arg=1, struct_kind="wfp", handle_arg=2, wfp_version=3,
         unregister_with=("FwpsCalloutUnregisterById0", "FwpsCalloutUnregisterByKey0")),
    _unreg("FwpsCalloutUnregisterById0", "wfp", "slot"),
    _unreg("FwpsCalloutUnregisterByKey0", "wfp", "guid"),
    # Bug check callbacks.
    _reg("KeRegisterBugCheckCallback", "bugcheck", "bugcheck_callback", callback_arg=1, role="bugcheck_callback",
         record_arg=0, extra=(("Component", 4),), unregister_with=("KeDeregisterBugCheckCallback",)),
    _unreg("KeDeregisterBugCheckCallback", "bugcheck", "record"),
    _reg("KeRegisterBugCheckReasonCallback", "bugcheck_reason", "bugcheck_reason_callback", callback_arg=1,
         role="bugcheck_reason_callback", record_arg=0, extra=(("Reason", 2), ("Component", 3)),
         unregister_with=("KeDeregisterBugCheckReasonCallback",)),
    _unreg("KeDeregisterBugCheckReasonCallback", "bugcheck_reason", "record"),
    # Power setting notifications.
    _reg("PoRegisterPowerSettingCallback", "power_setting", "power_setting_callback", callback_arg=2,
         role="power_setting_callback", handle_arg=4, extra=(("SettingGuid", 1),),
         unregister_with=("PoUnregisterPowerSettingCallback",)),
    _unreg("PoUnregisterPowerSettingCallback", "power_setting", "slot"),
    # Executive callback objects.
    _reg("ExRegisterCallback", "ex_callback", "ex_callback", callback_arg=1, role="ex_callback",
         handle_from_result=True, extra=(("CallbackObject", 0),), unregister_with=("ExUnregisterCallback",)),
    _unreg("ExUnregisterCallback", "ex_callback", "slot"),
    ApiSpec(name="ExCreateCallback", action="aux", group="ex_callback", kind="callback_object",
            extra=(("CallbackObject", 0), ("ObjectAttributes", 1))),
    ApiSpec(name="RtlInitUnicodeString", action="aux", group="strings", kind="unicode_string",
            extra=(("DestinationString", 0), ("SourceString", 1))),
)

_BY_NAME = MappingProxyType({spec.name.lower(): spec for spec in API_SPECS})


def api_names() -> Tuple[str, ...]:
    return tuple(spec.name for spec in API_SPECS)


def spec_for(name: str) -> Optional[ApiSpec]:
    """The spec of the API called ``name`` (exact, case-insensitive), else ``None``."""
    if not isinstance(name, str):
        return None
    return _BY_NAME.get(name.strip().lower())


def canonical_api(name: object, decorated: bool = True) -> Optional[str]:
    """The table name a symbol name refers to, else ``None``.

    With ``decorated`` (an imported symbol) import decorations are stripped first;
    otherwise only the exact name matches.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    candidates = [name.strip()]
    if decorated:
        candidates.append(clean_import_name(name))
    for candidate in candidates:
        spec = spec_for(candidate)
        if spec is not None:
            return spec.name
    return None


# callback roles


@dataclass(frozen=True)
class RoleSpec:
    """A callback role: its default-name stem, title and WDK prototype.

    ``params`` holds ``(WDK type, fallback type, parameter name)``; the fallback
    uses only built-in C types, for views without the WDK type libraries.
    """

    name: str
    stem: str
    title: str
    returns: Tuple[str, str]
    params: Tuple[Tuple[str, str, str], ...]


_P = "void*"


def _role(name: str, stem: str, title: str, returns: Tuple[str, str], *params: Tuple[str, str, str]) -> RoleSpec:
    return RoleSpec(name, stem, title, returns, tuple(params))


_VOID = ("void", "void")
_NTSTATUS = ("NTSTATUS", "int32_t")

_ROLE_LIST: Tuple[RoleSpec, ...] = (
    _role("process_notify", "ProcessNotify", "process creation notify routine", _VOID,
          ("HANDLE", _P, "ParentId"), ("HANDLE", _P, "ProcessId"), ("BOOLEAN", "uint8_t", "Create")),
    _role("process_notify_ex", "ProcessNotifyEx", "process creation notify routine (Ex)", _VOID,
          ("PEPROCESS", _P, "Process"), ("HANDLE", _P, "ProcessId"),
          ("PPS_CREATE_NOTIFY_INFO", _P, "CreateInfo")),
    _role("thread_notify", "ThreadNotify", "thread creation notify routine", _VOID,
          ("HANDLE", _P, "ProcessId"), ("HANDLE", _P, "ThreadId"), ("BOOLEAN", "uint8_t", "Create")),
    _role("image_notify", "ImageNotify", "image load notify routine", _VOID,
          ("PUNICODE_STRING", _P, "FullImageName"), ("HANDLE", _P, "ProcessId"), ("PIMAGE_INFO", _P, "ImageInfo")),
    _role("ob_pre", "ObPreOperation", "object pre-operation callback", ("OB_PREOP_CALLBACK_STATUS", "int32_t"),
          ("PVOID", _P, "RegistrationContext"), ("POB_PRE_OPERATION_INFORMATION", _P, "OperationInformation")),
    _role("ob_post", "ObPostOperation", "object post-operation callback", _VOID,
          ("PVOID", _P, "RegistrationContext"), ("POB_POST_OPERATION_INFORMATION", _P, "OperationInformation")),
    _role("registry_callback", "RegistryCallback", "registry callback", _NTSTATUS,
          ("PVOID", _P, "CallbackContext"), ("PVOID", _P, "Argument1"), ("PVOID", _P, "Argument2")),
    _role("flt_pre", "FltPreOperation", "mini-filter pre-operation callback",
          ("FLT_PREOP_CALLBACK_STATUS", "int32_t"),
          ("PFLT_CALLBACK_DATA", _P, "Data"), ("PCFLT_RELATED_OBJECTS", _P, "FltObjects"),
          ("PVOID*", "void**", "CompletionContext")),
    _role("flt_post", "FltPostOperation", "mini-filter post-operation callback",
          ("FLT_POSTOP_CALLBACK_STATUS", "int32_t"),
          ("PFLT_CALLBACK_DATA", _P, "Data"), ("PCFLT_RELATED_OBJECTS", _P, "FltObjects"),
          ("PVOID", _P, "CompletionContext"), ("FLT_POST_OPERATION_FLAGS", "uint32_t", "Flags")),
    _role("flt_unload", "FilterUnload", "mini-filter unload callback", _NTSTATUS,
          ("FLT_FILTER_UNLOAD_FLAGS", "uint32_t", "Flags")),
    _role("flt_instance_setup", "InstanceSetup", "mini-filter instance setup callback", _NTSTATUS,
          ("PCFLT_RELATED_OBJECTS", _P, "FltObjects"), ("FLT_INSTANCE_SETUP_FLAGS", "uint32_t", "Flags"),
          ("DEVICE_TYPE", "uint32_t", "VolumeDeviceType"),
          ("FLT_FILESYSTEM_TYPE", "uint32_t", "VolumeFilesystemType")),
    _role("flt_instance_query_teardown", "InstanceQueryTeardown", "mini-filter instance query teardown callback",
          _NTSTATUS, ("PCFLT_RELATED_OBJECTS", _P, "FltObjects"),
          ("FLT_INSTANCE_QUERY_TEARDOWN_FLAGS", "uint32_t", "Flags")),
    _role("flt_instance_teardown_start", "InstanceTeardownStart", "mini-filter instance teardown start callback",
          _VOID, ("PCFLT_RELATED_OBJECTS", _P, "FltObjects"), ("FLT_INSTANCE_TEARDOWN_FLAGS", "uint32_t", "Reason")),
    _role("flt_instance_teardown_complete", "InstanceTeardownComplete",
          "mini-filter instance teardown complete callback", _VOID,
          ("PCFLT_RELATED_OBJECTS", _P, "FltObjects"), ("FLT_INSTANCE_TEARDOWN_FLAGS", "uint32_t", "Reason")),
    _role("flt_generate_file_name", "GenerateFileName", "mini-filter name provider: generate file name", _NTSTATUS,
          ("PFLT_INSTANCE", _P, "Instance"), ("PFILE_OBJECT", _P, "FileObject"),
          ("PFLT_CALLBACK_DATA", _P, "CallbackData"), ("FLT_FILE_NAME_OPTIONS", "uint32_t", "NameOptions"),
          ("PBOOLEAN", "uint8_t*", "CacheFileNameInformation"), ("PFLT_NAME_CONTROL", _P, "FileName")),
    _role("flt_normalize_name_component", "NormalizeNameComponent",
          "mini-filter name provider: normalize name component", _NTSTATUS,
          ("PFLT_INSTANCE", _P, "Instance"), ("PCUNICODE_STRING", _P, "ParentDirectory"),
          ("USHORT", "uint16_t", "VolumeNameLength"), ("PCUNICODE_STRING", _P, "Component"),
          ("PFILE_NAMES_INFORMATION", _P, "ExpandComponentName"),
          ("ULONG", "uint32_t", "ExpandComponentNameLength"), ("FLT_NORMALIZE_NAME_FLAGS", "uint32_t", "Flags"),
          ("PVOID*", "void**", "NormalizationContext")),
    _role("flt_normalize_context_cleanup", "NormalizeContextCleanup",
          "mini-filter name provider: normalization context cleanup", _VOID,
          ("PVOID*", "void**", "NormalizationContext")),
    _role("flt_transaction_notification", "TransactionNotification", "mini-filter transaction notification callback",
          _NTSTATUS, ("PCFLT_RELATED_OBJECTS", _P, "FltObjects"), ("PFLT_CONTEXT", _P, "TransactionContext"),
          ("ULONG", "uint32_t", "NotificationMask")),
    _role("flt_normalize_name_component_ex", "NormalizeNameComponentEx",
          "mini-filter name provider: normalize name component (Ex)", _NTSTATUS,
          ("PFLT_INSTANCE", _P, "Instance"), ("PFILE_OBJECT", _P, "FileObject"),
          ("PCUNICODE_STRING", _P, "ParentDirectory"), ("USHORT", "uint16_t", "VolumeNameLength"),
          ("PCUNICODE_STRING", _P, "Component"), ("PFILE_NAMES_INFORMATION", _P, "ExpandComponentName"),
          ("ULONG", "uint32_t", "ExpandComponentNameLength"), ("FLT_NORMALIZE_NAME_FLAGS", "uint32_t", "Flags"),
          ("PVOID*", "void**", "NormalizationContext")),
    _role("flt_section_notification", "SectionNotification", "mini-filter section conflict notification callback",
          _NTSTATUS, ("PFLT_INSTANCE", _P, "Instance"), ("PFLT_CONTEXT", _P, "SectionContext"),
          ("PFLT_CALLBACK_DATA", _P, "Data")),
    _role("flt_context_cleanup", "ContextCleanup", "mini-filter context cleanup callback", _VOID,
          ("PFLT_CONTEXT", _P, "Context"), ("FLT_CONTEXT_TYPE", "uint16_t", "ContextType")),
    _role("flt_context_allocate", "ContextAllocate", "mini-filter context allocate callback", ("PVOID", _P),
          ("POOL_TYPE", "uint32_t", "PoolType"), ("SIZE_T", "size_t", "Size"),
          ("FLT_CONTEXT_TYPE", "uint16_t", "ContextType")),
    _role("flt_context_free", "ContextFree", "mini-filter context free callback", _VOID,
          ("PVOID", _P, "Pool"), ("FLT_CONTEXT_TYPE", "uint16_t", "ContextType")),
    _role("wfp_classify0", "WfpClassify", "WFP classify function (0)", _VOID,
          ("const FWPS_INCOMING_VALUES0*", _P, "inFixedValues"),
          ("const FWPS_INCOMING_METADATA_VALUES0*", _P, "inMetaValues"), ("void*", _P, "layerData"),
          ("const FWPS_FILTER0*", _P, "filter"), ("UINT64", "uint64_t", "flowContext"),
          ("FWPS_CLASSIFY_OUT0*", _P, "classifyOut")),
    _role("wfp_classify1", "WfpClassify", "WFP classify function (1)", _VOID,
          ("const FWPS_INCOMING_VALUES0*", _P, "inFixedValues"),
          ("const FWPS_INCOMING_METADATA_VALUES0*", _P, "inMetaValues"), ("void*", _P, "layerData"),
          ("const void*", _P, "classifyContext"), ("const FWPS_FILTER1*", _P, "filter"),
          ("UINT64", "uint64_t", "flowContext"), ("FWPS_CLASSIFY_OUT0*", _P, "classifyOut")),
    _role("wfp_classify2", "WfpClassify", "WFP classify function (2)", _VOID,
          ("const FWPS_INCOMING_VALUES0*", _P, "inFixedValues"),
          ("const FWPS_INCOMING_METADATA_VALUES0*", _P, "inMetaValues"), ("void*", _P, "layerData"),
          ("const void*", _P, "classifyContext"), ("const FWPS_FILTER2*", _P, "filter"),
          ("UINT64", "uint64_t", "flowContext"), ("FWPS_CLASSIFY_OUT0*", _P, "classifyOut")),
    _role("wfp_classify3", "WfpClassify", "WFP classify function (3)", _VOID,
          ("const FWPS_INCOMING_VALUES0*", _P, "inFixedValues"),
          ("const FWPS_INCOMING_METADATA_VALUES0*", _P, "inMetaValues"), ("void*", _P, "layerData"),
          ("const void*", _P, "classifyContext"), ("const FWPS_FILTER3*", _P, "filter"),
          ("UINT64", "uint64_t", "flowContext"), ("FWPS_CLASSIFY_OUT0*", _P, "classifyOut")),
    _role("wfp_notify0", "WfpNotify", "WFP notify function (0)", _NTSTATUS,
          ("FWPS_CALLOUT_NOTIFY_TYPE", "uint32_t", "notifyType"), ("const GUID*", _P, "filterKey"),
          ("const FWPS_FILTER0*", _P, "filter")),
    _role("wfp_notify1", "WfpNotify", "WFP notify function (1)", _NTSTATUS,
          ("FWPS_CALLOUT_NOTIFY_TYPE", "uint32_t", "notifyType"), ("const GUID*", _P, "filterKey"),
          ("const FWPS_FILTER1*", _P, "filter")),
    _role("wfp_notify2", "WfpNotify", "WFP notify function (2)", _NTSTATUS,
          ("FWPS_CALLOUT_NOTIFY_TYPE", "uint32_t", "notifyType"), ("const GUID*", _P, "filterKey"),
          ("const FWPS_FILTER2*", _P, "filter")),
    _role("wfp_notify3", "WfpNotify", "WFP notify function (3)", _NTSTATUS,
          ("FWPS_CALLOUT_NOTIFY_TYPE", "uint32_t", "notifyType"), ("const GUID*", _P, "filterKey"),
          ("const FWPS_FILTER3*", _P, "filter")),
    _role("wfp_flow_delete", "WfpFlowDelete", "WFP flow delete notify function", _VOID,
          ("UINT16", "uint16_t", "layerId"), ("UINT32", "uint32_t", "calloutId"),
          ("UINT64", "uint64_t", "flowContext")),
    _role("bugcheck_callback", "BugCheckCallback", "bug check callback", _VOID,
          ("PVOID", _P, "Buffer"), ("ULONG", "uint32_t", "Length")),
    _role("bugcheck_reason_callback", "BugCheckReasonCallback", "bug check reason callback", _VOID,
          ("KBUGCHECK_CALLBACK_REASON", "uint32_t", "Reason"),
          ("struct _KBUGCHECK_REASON_CALLBACK_RECORD*", _P, "Record"), ("PVOID", _P, "ReasonSpecificData"),
          ("ULONG", "uint32_t", "ReasonSpecificDataLength")),
    _role("power_setting_callback", "PowerSettingCallback", "power setting callback", _NTSTATUS,
          ("LPCGUID", _P, "SettingGuid"), ("PVOID", _P, "Value"), ("ULONG", "uint32_t", "ValueLength"),
          ("PVOID", _P, "Context")),
    _role("ex_callback", "ExCallback", "callback object function", _VOID,
          ("PVOID", _P, "CallbackContext"), ("PVOID", _P, "Argument1"), ("PVOID", _P, "Argument2")),
)

ROLES = MappingProxyType({spec.name: spec for spec in _ROLE_LIST})


def role(name: str) -> RoleSpec:
    found = ROLES.get(name)
    if found is None:
        raise ValueError(f"unknown callback role {name!r}")
    return found


def prototype(role_name: str, function_name: str, *, typed: bool = True, calling_convention: str = "") -> str:
    """A C function declaration for ``role_name`` named ``function_name``.

    ``typed`` uses the WDK type names; otherwise only built-in C types, which every
    view can parse.  ``calling_convention`` (for example ``__stdcall`` on 32-bit x86)
    is placed before the name when given.
    """
    spec = role(role_name)
    if not function_name or not function_name.replace("_", "a").isalnum():
        raise ValueError(f"invalid function name {function_name!r}")
    index = 0 if typed else 1
    params = ", ".join(f"{param[index]} {param[2]}" for param in spec.params) or "void"
    convention = f"{calling_convention} " if calling_convention else ""
    return f"{spec.returns[index]} {convention}{function_name}({params})"
