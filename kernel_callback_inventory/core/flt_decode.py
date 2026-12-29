"""FLT_REGISTRATION, FLT_OPERATION_REGISTRATION and FLT_CONTEXT_REGISTRATION decoders (``fltkernel.h``).

FLT_REGISTRATION field offsets (64-bit pointers / 32-bit pointers)::

    USHORT Size                            0 / 0
    USHORT Version                         2 / 2
    FLT_REGISTRATION_FLAGS Flags           4 / 4
    ContextRegistration                    8 / 8
    OperationRegistration                 16 / 12
    FilterUnloadCallback                  24 / 16
    InstanceSetupCallback                 32 / 20
    InstanceQueryTeardownCallback         40 / 24
    InstanceTeardownStartCallback         48 / 28
    InstanceTeardownCompleteCallback      56 / 32
    GenerateFileNameCallback              64 / 36
    NormalizeNameComponentCallback        72 / 40
    NormalizeContextCleanupCallback       80 / 44
    TransactionNotificationCallback       88 / 48   (version 0x0201 and later)
    NormalizeNameComponentExCallback      96 / 52   (version 0x0201 and later)
    SectionNotificationCallback          104 / 56   (version 0x0202 and later)

FLT_OPERATION_REGISTRATION: UCHAR MajorFunction (0), ULONG Flags (4), PreOperation
(8 / 8), PostOperation (16 / 12), Reserved1 (24 / 16); 32 / 20 bytes; the array
ends at ``MajorFunction == IRP_MJ_OPERATION_END``.

FLT_CONTEXT_REGISTRATION: USHORT ContextType (0), USHORT Flags (2),
ContextCleanupCallback (8 / 4), SIZE_T Size (16 / 8), ULONG PoolTag (24 / 12),
ContextAllocateCallback (32 / 16), ContextFreeCallback (40 / 20), Reserved1
(48 / 24); 56 / 28 bytes; the array ends at ``ContextType == FLT_CONTEXT_END``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Callable, Dict, List, Optional, Tuple

from .byte_reader import ByteReader
from .errors import ParseError
from .memory import Memory, control_note, label_note, runtime_note, viable
from .model import ArgValue, Field, fit

Overlay = Dict[int, List[Tuple[int, ArgValue]]]

__all__ = [
    "FLT_CALLBACK_FIELDS",
    "FltContext",
    "FltOperation",
    "FltRegistration",
    "IRP_MJ_OPERATION_END",
    "MAX_FLT_CONTEXTS",
    "MAX_FLT_OPERATIONS",
    "context_type_name",
    "decode_flt_registration",
    "major_function_name",
    "registration_flag_names",
]

IRP_MJ_OPERATION_END = 0x80
FLT_CONTEXT_END = 0xFFFF
#: Most operation / context entries decoded from one registration before the decoder stops.
MAX_FLT_OPERATIONS = 256
MAX_FLT_CONTEXTS = 64

_MAJOR_NAMES = (
    "IRP_MJ_CREATE", "IRP_MJ_CREATE_NAMED_PIPE", "IRP_MJ_CLOSE", "IRP_MJ_READ", "IRP_MJ_WRITE",
    "IRP_MJ_QUERY_INFORMATION", "IRP_MJ_SET_INFORMATION", "IRP_MJ_QUERY_EA", "IRP_MJ_SET_EA",
    "IRP_MJ_FLUSH_BUFFERS", "IRP_MJ_QUERY_VOLUME_INFORMATION", "IRP_MJ_SET_VOLUME_INFORMATION",
    "IRP_MJ_DIRECTORY_CONTROL", "IRP_MJ_FILE_SYSTEM_CONTROL", "IRP_MJ_DEVICE_CONTROL",
    "IRP_MJ_INTERNAL_DEVICE_CONTROL", "IRP_MJ_SHUTDOWN", "IRP_MJ_LOCK_CONTROL", "IRP_MJ_CLEANUP",
    "IRP_MJ_CREATE_MAILSLOT", "IRP_MJ_QUERY_SECURITY", "IRP_MJ_SET_SECURITY", "IRP_MJ_POWER",
    "IRP_MJ_SYSTEM_CONTROL", "IRP_MJ_DEVICE_CHANGE", "IRP_MJ_QUERY_QUOTA", "IRP_MJ_SET_QUOTA", "IRP_MJ_PNP",
)
#: Filter-manager pseudo major functions, ``((UCHAR)-n)``.
_PSEUDO_MAJORS = MappingProxyType({
    0xFF: "IRP_MJ_ACQUIRE_FOR_SECTION_SYNCHRONIZATION",
    0xFE: "IRP_MJ_RELEASE_FOR_SECTION_SYNCHRONIZATION",
    0xFD: "IRP_MJ_ACQUIRE_FOR_MOD_WRITE",
    0xFC: "IRP_MJ_RELEASE_FOR_MOD_WRITE",
    0xFB: "IRP_MJ_ACQUIRE_FOR_CC_FLUSH",
    0xFA: "IRP_MJ_RELEASE_FOR_CC_FLUSH",
    0xF9: "IRP_MJ_QUERY_OPEN",
    0xF3: "IRP_MJ_FAST_IO_CHECK_IF_POSSIBLE",
    0xF2: "IRP_MJ_NETWORK_QUERY_OPEN",
    0xF1: "IRP_MJ_MDL_READ",
    0xF0: "IRP_MJ_MDL_READ_COMPLETE",
    0xEF: "IRP_MJ_PREPARE_MDL_WRITE",
    0xEE: "IRP_MJ_MDL_WRITE_COMPLETE",
    0xED: "IRP_MJ_VOLUME_MOUNT",
    0xEC: "IRP_MJ_VOLUME_DISMOUNT",
})
_REGISTRATION_FLAGS = (
    (0x1, "FLTFL_REGISTRATION_DO_NOT_SUPPORT_SERVICE_STOP"),
    (0x2, "FLTFL_REGISTRATION_SUPPORT_NPFS_MSFS"),
    (0x4, "FLTFL_REGISTRATION_SUPPORT_DAX_VOLUME"),
    (0x8, "FLTFL_REGISTRATION_SUPPORT_WCOS"),
)
_OPERATION_FLAGS = (
    (0x1, "FLTFL_OPERATION_REGISTRATION_SKIP_PAGING_IO"),
    (0x2, "FLTFL_OPERATION_REGISTRATION_SKIP_CACHED_IO"),
    (0x4, "FLTFL_OPERATION_REGISTRATION_SKIP_NON_DASD_IO"),
    (0x8, "FLTFL_OPERATION_REGISTRATION_SKIP_NON_CACHED_NON_PAGING_IO"),
)
_CONTEXT_TYPES = (
    (0x0001, "FLT_VOLUME_CONTEXT"),
    (0x0002, "FLT_INSTANCE_CONTEXT"),
    (0x0004, "FLT_FILE_CONTEXT"),
    (0x0008, "FLT_STREAM_CONTEXT"),
    (0x0010, "FLT_STREAMHANDLE_CONTEXT"),
    (0x0020, "FLT_TRANSACTION_CONTEXT"),
    (0x0040, "FLT_SECTION_CONTEXT"),
)

#: (role, field name, 64-bit offset, 32-bit offset, first version that has the field).
FLT_CALLBACK_FIELDS: Tuple[Tuple[str, str, int, int, int], ...] = (
    ("flt_unload", "FilterUnloadCallback", 24, 16, 0x0200),
    ("flt_instance_setup", "InstanceSetupCallback", 32, 20, 0x0200),
    ("flt_instance_query_teardown", "InstanceQueryTeardownCallback", 40, 24, 0x0200),
    ("flt_instance_teardown_start", "InstanceTeardownStartCallback", 48, 28, 0x0200),
    ("flt_instance_teardown_complete", "InstanceTeardownCompleteCallback", 56, 32, 0x0200),
    ("flt_generate_file_name", "GenerateFileNameCallback", 64, 36, 0x0200),
    ("flt_normalize_name_component", "NormalizeNameComponentCallback", 72, 40, 0x0200),
    ("flt_normalize_context_cleanup", "NormalizeContextCleanupCallback", 80, 44, 0x0200),
    ("flt_transaction_notification", "TransactionNotificationCallback", 88, 48, 0x0201),
    ("flt_normalize_name_component_ex", "NormalizeNameComponentExCallback", 96, 52, 0x0201),
    ("flt_section_notification", "SectionNotificationCallback", 104, 56, 0x0202),
)
#: Known versions and their structure sizes (64-bit, 32-bit).
_SIZES = MappingProxyType({0x0200: (88, 48), 0x0201: (104, 56), 0x0202: (112, 60), 0x0203: (112, 60)})
_LATEST = 0x0203


def major_function_name(major: int) -> str:
    if 0 <= major < len(_MAJOR_NAMES):
        return _MAJOR_NAMES[major]
    if major == IRP_MJ_OPERATION_END:
        return "IRP_MJ_OPERATION_END"
    return _PSEUDO_MAJORS.get(major, f"IRP_MJ_{major:#04x}")


def _flag_names(value: int, table: Tuple[Tuple[int, str], ...]) -> List[str]:
    names = [name for bit, name in table if value & bit]
    rest = value
    for bit, _name in table:
        rest &= ~bit
    if rest:
        names.append(f"{rest:#x}")
    return names


def registration_flag_names(flags: int) -> List[str]:
    return _flag_names(flags, _REGISTRATION_FLAGS)


def context_type_name(value: int) -> str:
    for bit, name in _CONTEXT_TYPES:
        if value == bit:
            return name
    return f"{value:#06x}"


@dataclass
class FltOperation:
    index: int
    major: int
    major_name: str
    flags: int
    flag_names: List[str]
    pre: Field
    post: Field
    #: The fields of this entry that code stores at run time (``MajorFunction``, ``Flags``).
    runtime: List[str] = field(default_factory=list)
    #: The image address of the entry (its provenance decides whether ``major_name`` may name a callback).
    address: Optional[int] = None
    #: Why this entry may not be part of the registration (empty: it is): the array pointer or an earlier
    #: terminator is also set at run time, so the entry exists under only one of the values.
    conditional: str = ""
    #: The decoded ``Flags`` field (``flag_names`` is ``["unresolved"]`` when its run-time value is not resolved).
    flags_field: Field = field(default_factory=lambda: Field(0))


@dataclass
class FltContext:
    index: int
    context_type: int
    type_name: str
    flags: int
    size: Optional[int]
    pool_tag: str
    cleanup: Field
    allocate: Field
    free: Field
    #: False when code stores a ``Size`` at run time that is not resolved.
    size_resolved: bool = True
    #: The fields of this entry that code stores at run time (``ContextType``, ``Flags``, ``Size``, ``PoolTag``).
    runtime: List[str] = field(default_factory=list)
    #: Why this entry may not be part of the registration (empty: it is), as for :class:`FltOperation`.
    conditional: str = ""
    #: The image address of the entry (its provenance decides whether ``type_name`` may label a callback).
    address: Optional[int] = None
    #: The decoded ``Size`` and ``PoolTag`` fields (``size`` / ``pool_tag`` are their rendered values).
    size_field: Field = field(default_factory=lambda: Field(0))
    pool_tag_field: Field = field(default_factory=lambda: Field(0))


@dataclass
class FltRegistration:
    address: int
    size: int
    version: int
    flags: int
    flag_names: List[str]
    callbacks: Dict[str, Field] = field(default_factory=dict)
    operations: List[FltOperation] = field(default_factory=list)
    contexts: List[FltContext] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    operations_pointer: Optional[int] = None
    contexts_pointer: Optional[int] = None
    #: False when code stores ``Flags`` at run time from a value that is not resolved (``flag_names`` is
    #: then ``["unresolved"]`` and ``flags`` is not a fact).
    flags_resolved: bool = True
    #: The notes that describe data the decoder could not read or stopped at a cap (a subset of ``notes``).
    losses: List[str] = field(default_factory=list)
    #: The header fields code stores at run time (``Size``, ``Version``, ``Flags``).
    runtime: List[str] = field(default_factory=list)
    #: The decoded ``Version`` field (``version`` is the layout used when it is not resolved).
    version_field: Field = field(default_factory=lambda: Field(0))
    #: Values that may or may not apply (an array pointer or terminator set at run time to another value than the
    #: image's); both are followed, and the report lists each of these as unresolved and as a warning.
    uncertain: List[str] = field(default_factory=list)
    #: Why a callback field may not be part of the registration (keyed by role; absent: it is): the field exists
    #: only under some of the versions the registration may carry (``Version`` is also set at run time).
    callback_conditions: Dict[str, str] = field(default_factory=dict)
    #: The decoded ``Flags`` field (``flag_names`` is ``["unresolved"]`` when its run-time value is not resolved).
    flags_field: Field = field(default_factory=lambda: Field(0))
    #: The decoded ``Size`` field (``size`` is its value, or the image value when it is not resolved).
    size_value: Field = field(default_factory=lambda: Field(0))

    def lose(self, message: str) -> None:
        self.notes.append(message)
        self.losses.append(message)

    def doubt(self, note: Optional[str]) -> None:
        """Record a value that may or may not apply: a note, and an entry of ``uncertain`` (the single place)."""
        if note:
            self.notes.append(note)
            self.uncertain.append(note)


def _pool_tag(raw: bytes) -> str:
    return "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in raw)


def _scalar(memory: Memory, reader: ByteReader, offset: int, width: int, overlay: Overlay, label: str,
            notes: List[str], runtime: List[str], key: str) -> Optional[int]:
    """A non-callback field, run-time stores included; ``None`` (with a note) when its run-time value is unknown.

    Every integer field of the filter entries is read through :meth:`Memory.scalar`, so
    none shows its static bytes when code stores into it, and a resolved run-time value
    is noted (with the image value) and listed in ``runtime`` under ``key``.
    """
    return memory.scalar(reader, offset, width, overlay, label, notes, runtime, key).value


def _version_layouts(value: Field, where: str, notes: List[str]) -> Tuple[int, List[int], int, Optional[str]]:
    """``(version shown, layouts to decode, layout every reading shares, doubt note)`` of the ``Version`` field.

    ``Version`` decides which callback fields exist, so it is a control value like an array
    pointer (:meth:`Field.possible`): a run-time value other than the image's is followed
    both ways.  The fields of the larger layout are decoded and those that exist under
    only some of the values are conditional (``certain`` is the layout all of them share).
    A run-time value that is not 2.x raises :class:`ParseError`; an image value that is
    not 2.x is named in a note and not followed (the registration fails under it; the
    single rule of :func:`viable`).  An unresolved value decodes the image's layout AND the
    latest one (the run-time version may be newer), and every field after version 0x0200
    is conditional (it may also be older), so no field of any layout is dropped.
    """
    values = viable(value, "Version", _rejected_version, notes, lambda v: f"{v:#06x}")
    if values is None:
        # The run-time version is not known: it may be any 2.x version, so the fields of every layout up to the
        # latest are decoded (never only the image's), and every field after version 0x0200 is conditional.
        static = value.static or 0
        version = static if static >> 8 == 0x02 else _LATEST
        layout = version if version in _SIZES else _LATEST
        layouts = [layout] + ([_LATEST] if layout != _LATEST else [])
        notes.append(f"Version {value.explain()}; decoded with the {layout:#06x} layout (the image holds "
                     f"{static:#06x}) and the fields up to the {_LATEST:#06x} layout, because the run-time version "
                     "may be any 2.x version; the callback fields that only later versions have are listed as "
                     "conditional")
        return version, layouts, min(_SIZES), None
    version = values[0]
    if _rejected_version(version):
        raise ParseError(f"Version {version:#06x} is not an FLT_REGISTRATION version (0x02xx)", where)
    if value.runtime:
        image = "" if value.static is None else f" (the image holds {value.static:#06x})"
        notes.append(f"Version {version:#06x} is set at run time{image}; the run-time value is shown")
    layouts: List[int] = []
    for candidate in values:
        layout = candidate if candidate in _SIZES else _LATEST
        if layout != candidate:
            notes.append(f"unknown FLT_REGISTRATION version {candidate:#06x}; decoded with the {layout:#06x} layout")
        if layout not in layouts:
            layouts.append(layout)
    doubt = None
    if len(layouts) > 1:
        doubt = control_note(value, "Version", "the callback fields of both layouts are decoded and those that exist in "
                             "only one of them are listed as conditional", values)
    return version, layouts, min(layouts), doubt


def _rejected_version(version: int) -> Optional[str]:
    """Why ``FltRegisterFilter`` rejects ``version`` (``None``: a 2.x version it accepts); for :func:`viable`."""
    if version >> 8 == 0x02:
        return None
    return "is not an FLT_REGISTRATION version (the filter cannot be registered with it)"


def decode_flt_registration(memory: Memory, address: int) -> FltRegistration:
    """Decode the FLT_REGISTRATION at ``address`` with its operation and context arrays.

    A header that is unreadable or whose version is not 2.x raises
    :class:`ParseError`.  Array problems (no terminator within the cap, an
    unreadable entry) are kept as notes (and in ``losses``) with "at least" counts.
    """
    wide = memory.pointer_size == 8
    where = f"FLT_REGISTRATION@{address:#x}"
    head = memory.reader(address, 8, where)
    largest = max(sizes[0 if wide else 1] for sizes in _SIZES.values())
    overlay = memory.overlay(address, largest)
    memory.require_filled(head, overlay, "the FLT_REGISTRATION header (Size, Version, Flags)")
    notes: List[str] = []
    size_value = memory.field(head, 0, 2, overlay)
    version_value = memory.field(head, 2, 2, overlay)
    size_field = size_value.value if size_value.value is not None else (size_value.static or 0)
    version, layouts, certain, version_doubt = _version_layouts(version_value, where, notes)
    layout_version = layouts[0]
    expected_sizes = [_SIZES[layout][0 if wide else 1] for layout in layouts]
    expected = max(expected_sizes)
    if size_value.value is None:
        notes.append(f"Size {size_value.explain()}; it is not checked")
    elif size_value.runtime:
        notes.append(runtime_note(size_value, "Size") or "")
    if size_value.value is not None and size_field not in expected_sizes:
        notes.append(f"Size is {size_field}, sizeof(FLT_REGISTRATION) for version {layout_version:#06x} is "
                     f"{expected_sizes[0]}")
    short = ""
    try:
        reader = memory.reader(address, expected, where)
    except ParseError as exc:
        # A later layout that runs past the readable image costs its extra fields only (said as a loss), never the
        # whole registration: the fields every possible version has are still decoded.
        smallest = _SIZES[min(layouts)][0 if wide else 1]
        if smallest >= expected:
            raise
        reader = memory.reader(address, smallest, where)
        layouts = [layout for layout in layouts if _SIZES[layout][0 if wide else 1] <= smallest]
        short = (f"only {smallest} bytes of the FLT_REGISTRATION are readable ({exc}); the callback fields that later "
                 "versions add are unknown")
    ptr = memory.pointer_size
    flags_field = memory.field(reader, 4, 4, overlay)
    flags = flags_field.value or 0
    flag_names = registration_flag_names(flags)
    if not flags_field.resolved:
        flag_names = ["unresolved"]
        notes.append(f"Flags {flags_field.explain()}; shown as unresolved")
    elif flags_field.runtime:
        notes.append(runtime_note(flags_field, "Flags") or "")
    result = FltRegistration(address, size_field, version, flags, flag_names, notes=notes,
                             flags_resolved=flags_field.resolved, version_field=version_value, flags_field=flags_field,
                             runtime=[name for name, value in (("Size", size_value), ("Version", version_value),
                                                               ("Flags", flags_field)) if value.runtime],
                             size_value=size_value)
    result.doubt(version_doubt)
    if short:
        result.lose(short)
    for role_name, name, off64, off32, since in FLT_CALLBACK_FIELDS:
        if max(layouts) < since:
            continue
        value = memory.field(reader, off64 if wide else off32, ptr, overlay)
        if value.value or value.source != "static":
            result.callbacks[role_name] = value
            if certain < since:  # the field exists under only some of the versions the registration may carry
                result.callback_conditions[role_name] = (
                    f"{name} exists only in FLT_REGISTRATION version {since:#06x} and later, and Version is also set "
                    "at run time, so it is used only if Version is that recent when the filter is registered")
    # The array pointers go through the provenance helper too: one set at run time is noted and marked.
    contexts = memory.scalar(reader, 8, ptr, overlay, "ContextRegistration", notes, result.runtime)
    operations = memory.scalar(reader, 16 if wide else 12, ptr, overlay, "OperationRegistration", notes,
                               result.runtime)
    result.contexts_pointer = contexts.value
    result.operations_pointer = operations.value
    arrays = (("ContextRegistration", contexts, _decode_contexts), ("OperationRegistration", operations,
                                                                      _decode_operations))
    for label, pointer, _decode in arrays:
        if pointer.possible() is None:
            result.lose(f"{label} is set at run time and is not decoded (it {pointer.explain()}), so the "
                        "callbacks of that array are unknown")
    for label, pointer, decode in reversed(arrays):  # the operations first, then the contexts
        values = pointer.possible() or ()
        result.doubt(control_note(pointer, label, "the arrays at both addresses are decoded and their entries are "
                                  "listed as conditional"))
        for start in values:  # at most two: the run-time pointer and the image pointer
            if start:
                moved = "" if len(values) < 2 else (f"the {label} array at {start:#x} is used only if {label} holds "
                                                    "that address when the filter is registered (it is also set at "
                                                    "run time)")
                decode(memory, start, result, where, moved)
    return result


#: What a label (MajorFunction, ContextType) that may hold two values means for the callbacks of its entry.
_LABEL_DOUBT = ("the callbacks of this entry are listed under the run-time value (marked as set at run time) and may "
                "be registered for the image value instead")


def _terminator(value: Field, end: int, label: str, result: FltRegistration,
                blank: bool, name: Callable[[int], str] = hex) -> Tuple[Optional[int], bool, str]:
    """``(value to decode, whether the array ends here, why the entries from here on are conditional)``.

    The single decision of both array terminators: a value code stores at run time that
    ends the array where the image does not (or the other way round) ends neither: the
    entry and every later one are decoded and listed as conditional, with a note.  When
    the entry is all zero in the image (``blank``: a ``.bss`` entry that code fills), its
    zero bytes are no value the kernel could see, so only the stored value counts.
    """
    values = value.possible()
    if values is None:
        return None, False, ""
    if blank:
        values = values[:1]
    rest = [v for v in values if v != end]
    if not rest:
        return end, True, ""
    if len(rest) == len(values):
        # Two values that both continue the array: the entry exists either way, but the label it gives its callbacks
        # (a major function, a context type) is one of the two, so neither is a fact (the single place, via label_note).
        result.doubt(label_note(value, label, name, _LABEL_DOUBT))
        return rest[0], False, ""
    note = control_note(value, label, "the array may end at this entry or continue: this entry and every later one "
                        "are decoded and listed as conditional")
    result.doubt(note)
    return rest[0], False, (f"{label} is also set at run time to the array terminator (or from it), so this entry is "
                            "used only if the array does not end here")


def _decode_operations(memory: Memory, start: int, result: FltRegistration, where: str, conditional: str = "") -> None:
    wide = memory.pointer_size == 8
    entry = 32 if wide else 20
    ptr = memory.pointer_size
    for index in range(MAX_FLT_OPERATIONS):
        entry_where = f"{where}.OperationRegistration[{index}]"
        entry_address = start + index * entry
        try:
            reader = memory.reader(entry_address, entry, entry_where)
        except ParseError as exc:
            result.lose(f"the operation array is not readable from entry {index} ({exc}); at least "
                                f"{index} operations were decoded and the rest are unknown")
            return
        overlay = memory.overlay(entry_address, entry)
        if memory.unfilled(reader, overlay):
            result.lose(f"operation entry {index} is all zero in the image and no code stores into it, so the array "
                        f"is probably filled at run time (for example by a copy); at least {index} operations were "
                        "decoded and the rest are unknown")
            return
        notes: List[str] = []
        runtime: List[str] = []
        label = f"MajorFunction of operation entry {index}"
        major, ends, why = _terminator(memory.scalar(reader, 0, 1, overlay, label, notes, runtime, "MajorFunction"),
                                       IRP_MJ_OPERATION_END, label, result, not any(reader.bytes(0, entry)),
                                       major_function_name)
        if ends:
            result.notes.extend(notes)  # a terminator stored at run time is still said
            return
        conditional = conditional or why
        flags_field = memory.scalar(reader, 4, 4, overlay, f"Flags of operation entry {index}", notes, runtime, "Flags")
        flags = flags_field.value
        result.notes.extend(notes)
        result.operations.append(FltOperation(
            index=index,
            major=-1 if major is None else major,
            major_name="unresolved" if major is None else major_function_name(major),
            flags=flags or 0,
            flag_names=["unresolved"] if flags is None else _flag_names(flags, _OPERATION_FLAGS),
            pre=memory.field(reader, 8, ptr, overlay),
            post=memory.field(reader, 16 if wide else 12, ptr, overlay),
            runtime=runtime,
            address=entry_address,
            conditional=conditional,
            flags_field=flags_field,
        ))
        if major is None:
            result.lose(f"MajorFunction of operation entry {index} is set at run time and is not resolved, so the "
                        f"end of the array is unknown; at least {index + 1} operations were decoded and the rest "
                        "are unknown")
            return
    result.lose(f"no IRP_MJ_OPERATION_END within the first {MAX_FLT_OPERATIONS} operation entries; at "
                        f"least {MAX_FLT_OPERATIONS} entries, only those were decoded")


def _decode_contexts(memory: Memory, start: int, result: FltRegistration, where: str, conditional: str = "") -> None:
    wide = memory.pointer_size == 8
    entry = 56 if wide else 28
    ptr = memory.pointer_size
    for index in range(MAX_FLT_CONTEXTS):
        entry_where = f"{where}.ContextRegistration[{index}]"
        entry_address = start + index * entry
        try:
            reader = memory.reader(entry_address, entry, entry_where)
        except ParseError as exc:
            result.lose(f"the context array is not readable from entry {index} ({exc}); at least "
                                f"{index} contexts were decoded and the rest are unknown")
            return
        overlay = memory.overlay(entry_address, entry)
        if memory.unfilled(reader, overlay):
            result.lose(f"context entry {index} is all zero in the image and no code stores into it, so the array is "
                        f"probably filled at run time (for example by a copy); at least {index} contexts were "
                        "decoded and the rest are unknown")
            return
        notes: List[str] = []
        runtime: List[str] = []
        label = f"ContextType of context entry {index}"
        context_type, ends, why = _terminator(memory.scalar(reader, 0, 2, overlay, label, notes, runtime, "ContextType"),
                                              FLT_CONTEXT_END, label, result, not any(reader.bytes(0, entry)),
                                              context_type_name)
        if ends:
            result.notes.extend(notes)  # a terminator stored at run time is still said
            return
        conditional = conditional or why
        flags = _scalar(memory, reader, 2, 2, overlay, f"Flags of context entry {index}", notes, runtime, "Flags")
        size_field = memory.scalar(reader, 16 if wide else 8, ptr, overlay, f"Size of context entry {index}", notes,
                                   runtime, "Size")
        tag_field = memory.scalar(reader, 24 if wide else 12, 4, overlay, f"PoolTag of context entry {index}", notes,
                                  runtime, "PoolTag")
        size, tag = size_field.value, tag_field.value
        result.notes.extend(notes)
        order = "little" if memory.little else "big"
        result.contexts.append(FltContext(
            index=index,
            context_type=-1 if context_type is None else context_type,
            type_name="unresolved" if context_type is None else context_type_name(context_type),
            flags=flags or 0,
            size=None if size is None or size == (1 << (8 * ptr)) - 1 else size,
            pool_tag="unresolved" if tag is None else _pool_tag(fit(tag, 4).to_bytes(4, order)),
            cleanup=memory.field(reader, 8 if wide else 4, ptr, overlay),
            allocate=memory.field(reader, 32 if wide else 16, ptr, overlay),
            free=memory.field(reader, 40 if wide else 20, ptr, overlay),
            size_resolved=size is not None,
            runtime=runtime,
            conditional=conditional,
            address=entry_address,
            size_field=size_field,
            pool_tag_field=tag_field,
        ))
        if context_type is None:
            result.lose(f"ContextType of context entry {index} is set at run time and is not resolved, so the end "
                        f"of the array is unknown; at least {index + 1} contexts were decoded and the rest are "
                        "unknown")
            return
    result.lose(f"no FLT_CONTEXT_END within the first {MAX_FLT_CONTEXTS} context entries; at least "
                        f"{MAX_FLT_CONTEXTS} entries, only those were decoded")
