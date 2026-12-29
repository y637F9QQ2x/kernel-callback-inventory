"""OB_CALLBACK_REGISTRATION / OB_OPERATION_REGISTRATION decoders (``wdm.h``).

Layouts (offsets for 64-bit pointers, x64 and ARM64 / 32-bit pointers, x86)::

    OB_CALLBACK_REGISTRATION            64-bit  32-bit
      USHORT Version                      0       0
      USHORT OperationRegistrationCount   2       2
      UNICODE_STRING Altitude             8       4
      PVOID RegistrationContext          24      12
      OB_OPERATION_REGISTRATION *OperationRegistration  32  16
      size                               40      20

    OB_OPERATION_REGISTRATION
      POBJECT_TYPE *ObjectType            0       0
      OB_OPERATION Operations (ULONG)     8       4
      PreOperation                       16       8
      PostOperation                      24      12
      size                               32      16
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from .errors import ParseError
from .memory import Memory, control_note, runtime_note, viable
from .model import Field
from .ntstructs import empty_altitude_note, read_unicode_string, runtime_text_note, symbol_label

__all__ = [
    "MAX_OB_OPERATIONS",
    "OB_FLT_REGISTRATION_VERSION",
    "ObOperation",
    "ObRegistration",
    "decode_ob_registration",
    "operation_names",
]

OB_FLT_REGISTRATION_VERSION = 0x0100
OB_OPERATION_HANDLE_CREATE = 0x1
OB_OPERATION_HANDLE_DUPLICATE = 0x2
#: Most operation entries decoded from one registration.
MAX_OB_OPERATIONS = 64

SymbolName = Optional[Callable[[int], Optional[str]]]


def operation_names(mask: int) -> List[str]:
    names = []
    if mask & OB_OPERATION_HANDLE_CREATE:
        names.append("OB_OPERATION_HANDLE_CREATE")
    if mask & OB_OPERATION_HANDLE_DUPLICATE:
        names.append("OB_OPERATION_HANDLE_DUPLICATE")
    rest = mask & ~(OB_OPERATION_HANDLE_CREATE | OB_OPERATION_HANDLE_DUPLICATE)
    if rest:
        names.append(f"{rest:#x}")
    return names


@dataclass
class ObOperation:
    index: int
    object_type: Optional[str]
    object_type_field: Field
    operations: Field
    pre: Field
    post: Field
    #: The fields of this entry that code stores at run time (``ObjectType``, ``Operations``).
    runtime: List[str] = field(default_factory=list)
    #: Why this entry may not be part of the registration (empty: it is): the count or the array pointer that
    #: selects it is also set at run time, so the entry exists under only one of the values.
    conditional: str = ""
    #: The image address of the entry.
    address: Optional[int] = None
    #: The object type the image holds when code sets ``ObjectType`` at run time to another one (``None``: the
    #: image holds none, or the same one); it is the alternative the report offers next to the run-time type.
    object_type_image: Optional[str] = None

    @property
    def operation_mask(self) -> Optional[int]:
        return self.operations.value


@dataclass
class ObRegistration:
    address: int
    version: int
    #: The declared entry count (``None``: set at run time from a value that is not resolved).
    operation_count: Optional[int]
    altitude: Optional[str]
    context: Field
    operations_pointer: Field
    operations: List[ObOperation] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    #: The notes that describe data the decoder could not read or stopped at a cap (a subset of ``notes``).
    losses: List[str] = field(default_factory=list)
    #: Whether ``version`` is the value the field holds (False: set at run time from an unresolved value).
    version_resolved: bool = True
    #: Whether the altitude comes from values code stores at run time.
    altitude_runtime: bool = False
    #: The header fields code stores at run time (``Version``, ``OperationRegistrationCount``).
    runtime: List[str] = field(default_factory=list)
    #: The decoded ``Version`` and ``OperationRegistrationCount`` fields (shown through :meth:`Field.rendered`).
    version_field: Field = field(default_factory=lambda: Field(0))
    count_field: Field = field(default_factory=lambda: Field(0))
    #: The image ranges read to produce ``altitude`` (its UNICODE_STRING and Buffer), for the provenance check.
    altitude_ranges: List[Tuple[int, int]] = field(default_factory=list)
    #: Values that may or may not apply (a count or array pointer set at run time to another value than the
    #: image's); both are followed, and the report lists each of these as unresolved and as a warning.
    uncertain: List[str] = field(default_factory=list)

    def lose(self, message: str) -> None:
        self.notes.append(message)
        self.losses.append(message)


def _object_type(type_field: Field, symbol_name: SymbolName) -> Optional[str]:
    """The object type shown for ``type_field``: its symbol name, else its known address (``None``: no value).

    A known non-NULL value whose symbol cannot be named keeps its address (as
    :func:`_object_type_change` shows it), never dropped as if it were not resolved.
    """
    if type_field.source == "runtime-load":
        return symbol_label(symbol_name, type_field.load_from)
    if type_field.value:
        return symbol_label(symbol_name, type_field.value) or f"{type_field.value:#x}"
    return None


def _object_type_change(type_field: Field, symbol_name: SymbolName,
                        index: int) -> Tuple[Optional[str], str, Optional[str]]:
    """``(image object type, note, doubt)`` for an ``ObjectType`` that code sets at run time.

    The note always names the value in the image (also for the usual
    ``mov rax, [__imp_PsThreadType]`` store, a ``runtime-load``), so it is never dropped
    without a word.  When the image holds another, non-NULL object type, whether the store
    runs before ``ObRegisterCallbacks`` is not known: the image type is returned as the
    alternative and the doubt (an unresolved item and a warning) names both.
    """
    label = f"OperationRegistration[{index}].ObjectType"
    shown = _object_type(type_field, symbol_name)  # a known non-NULL value is always named or shown as its address
    if shown is None and type_field.source == "runtime-load" and type_field.load_from is not None:
        shown = f"the value loaded from {type_field.load_from:#x}"
    elif shown is None:
        shown = "NULL" if type_field.value == 0 else "a value that is not resolved"
    static = type_field.static
    image = (symbol_label(symbol_name, static) or f"{static:#x}") if static else None
    if image is None:
        return None, f"{label} is set at run time to {shown} (the image holds NULL); the run-time value is shown", None
    if image == shown:
        return None, f"{label} is set at run time to {shown}, the object type the image holds too", None
    return image, (f"{label} is set at run time to {shown} and holds {image} in the image; the run-time value is "
                   "shown, marked as set at run time"), (
        f"{label} is set at run time to {shown} and holds {image} in the image; whether that store runs before the "
        "callbacks are registered (or at all) is not known, so the callbacks of this entry apply to one of the two "
        "object types")


def decode_ob_registration(memory: Memory, address: int, symbol_name: SymbolName = None) -> ObRegistration:
    """Decode the OB_CALLBACK_REGISTRATION at ``address`` and its operation array.

    The registration header must be readable and hold something the analysis sees
    (static bytes, run-time stores or an ``RtlInitUnicodeString`` call; else
    :class:`ParseError`, so a header filled at run time is never decoded from zeros); problems
    in the altitude or the operation array are kept as notes (and in ``losses``),
    and the entries read before a problem are kept.
    """
    wide = memory.pointer_size == 8
    where = f"OB_CALLBACK_REGISTRATION@{address:#x}"
    size = 40 if wide else 20
    reader = memory.reader(address, size, where)
    overlay = memory.overlay(address, size)
    memory.require_filled(reader, overlay, "the OB_CALLBACK_REGISTRATION")
    ptr = memory.pointer_size
    version_field = memory.field(reader, 0, 2, overlay)
    count_field = memory.field(reader, 2, 2, overlay)
    version = version_field.value or 0
    count = count_field.value
    context = memory.field(reader, 24 if wide else 12, ptr, overlay)
    ops_pointer = memory.field(reader, 32 if wide else 16, ptr, overlay)
    result = ObRegistration(address, version, count, None, context, ops_pointer,
                            version_resolved=version_field.resolved, version_field=version_field,
                            count_field=count_field,
                            runtime=[name for name, value in (("Version", version_field),
                                                              ("OperationRegistrationCount", count_field))
                                     if value.runtime])
    notes = result.notes
    runtime: List[str] = []
    with memory.trace() as altitude_ranges:
        try:
            result.altitude = read_unicode_string(memory, address + (8 if wide else 4), f"{where}.Altitude", runtime,
                                                  required=True)
        except ParseError as exc:
            result.lose(f"Altitude not readable: {exc}")
    result.altitude_ranges = list(altitude_ranges)
    if runtime and result.altitude is not None:
        result.altitude_runtime = True
        notes.append(runtime_text_note(memory, "Altitude", runtime, lambda: read_unicode_string(
            memory, address + (8 if wide else 4), f"{where}.Altitude", required=True), result.altitude)[0])
    if result.altitude == "":
        notes.append(empty_altitude_note("ObRegisterCallbacks"))
    if not version_field.resolved:
        notes.append(f"Version {version_field.explain()}; it is not checked")
    elif version_field.runtime:
        notes.append(runtime_note(version_field, "Version") or "")
    if version_field.resolved and (version & 0xFF00) != (OB_FLT_REGISTRATION_VERSION & 0xFF00):
        notes.append(f"Version {version:#06x} is not OB_FLT_REGISTRATION_VERSION ({OB_FLT_REGISTRATION_VERSION:#06x})")
    if count_field.runtime and count_field.value is not None:
        notes.append(runtime_note(count_field, "OperationRegistrationCount") or "")
    # An image count of 0 (or an image NULL array) under a run-time value is no alternative: ObRegisterCallbacks
    # rejects it, so the callbacks are registered only under the run-time value (the single rule of ``viable``).
    counts = viable(count_field, "OperationRegistrationCount", _rejected_count, notes)
    if counts is None:
        result.lose(f"OperationRegistrationCount {count_field.explain()}; the operation array is not decoded, so "
                    "its callbacks are unknown")
        return result
    _doubt(result, control_note(count_field, "OperationRegistrationCount", "the entries up to the larger count are "
                                "decoded and those beyond the smaller one are listed as conditional", counts))
    if max(counts) == 0:
        notes.append("OperationRegistrationCount is 0 (ObRegisterCallbacks rejects this)")
        return result
    if ops_pointer.runtime and ops_pointer.value:
        notes.append(runtime_note(ops_pointer, "OperationRegistration") or "")
        result.runtime.append("OperationRegistration")
    pointers = viable(ops_pointer, "OperationRegistration", _rejected_array, notes)
    _doubt(result, control_note(ops_pointer, "OperationRegistration", "the arrays at both addresses are decoded "
                                "and their entries are listed as conditional", pointers))
    starts = [p for p in pointers or () if p]
    if not starts:
        how = ops_pointer.explain() if ops_pointer.runtime else ""
        result.lose(f"OperationRegistration is not a static pointer{' (it ' + how + ')' if how else ''}; the "
                    f"operation array is filled at run time and is not decoded, so the callbacks of its {max(counts)} "
                    "entries are unknown")
        return result
    count = max(counts)
    decode = min(count, MAX_OB_OPERATIONS)
    if count > MAX_OB_OPERATIONS:
        result.lose(f"OperationRegistrationCount {count} exceeds the decoder limit; only the first "
                    f"{MAX_OB_OPERATIONS} entries were decoded (at least {count} entries are declared)")
    entry = 32 if wide else 16
    for start in starts:  # at most two: the run-time pointer and the image pointer
        moved = "" if len(pointers or ()) < 2 else (
            f"the operation array at {start:#x} is used only if OperationRegistration holds that address when "
            "the callbacks are registered (it is also set at run time)")
        unfilled: List[int] = []
        _decode_operations(memory, start, decode, count, min(counts), moved, entry, where, symbol_name, result,
                           unfilled)
        if unfilled:
            shown = ", ".join(str(i) for i in unfilled[:8]) + (", ..." if len(unfilled) > 8 else "")
            result.lose(f"{len(unfilled)} OperationRegistration entr{'y is' if len(unfilled) == 1 else 'ies are'} "
                        f"all zero in the image with no code storing into them (index {shown}); they are probably "
                        "filled at run time (for example by a copy), so their object types, operations and "
                        f"callbacks are unknown (at least {len(unfilled)} entries)")
    return result


def _rejected_count(count: int) -> Optional[str]:
    """Why ``ObRegisterCallbacks`` fails with ``count`` entries (``None``: it accepts it); for :func:`viable`."""
    return "ObRegisterCallbacks rejects (a count of 0)" if count == 0 else None


def _rejected_array(pointer: int) -> Optional[str]:
    """Why no callback can be registered through the array ``pointer`` (``None``: one can); for :func:`viable`."""
    return "is NULL (no operation array can be registered through it)" if pointer == 0 else None


def _doubt(result: ObRegistration, note: Optional[str]) -> None:
    """Record a value that may or may not apply: a note, and an entry of ``uncertain`` (the single place)."""
    if note:
        result.notes.append(note)
        result.uncertain.append(note)


def _decode_operations(memory: Memory, start: int, decode: int, count: int, certain: int, moved: str, entry: int,
                       where: str, symbol_name: SymbolName, result: ObRegistration, unfilled: List[int]) -> None:
    """Decode ``decode`` entries at ``start``; an entry at or past ``certain`` (or any, with ``moved``) is conditional."""
    wide = memory.pointer_size == 8
    ptr = memory.pointer_size
    notes = result.notes
    for index in range(decode):
        entry_address = start + index * entry
        entry_where = f"{where}.OperationRegistration[{index}]"
        try:
            ops = memory.reader(entry_address, entry, entry_where)
        except ParseError as exc:
            result.lose(f"operation entries from index {index} are not readable ({exc}); at least "
                         f"{count - index} of {count} entries were not decoded")
            break
        ops_overlay = memory.overlay(entry_address, entry)
        if memory.unfilled(ops, ops_overlay):
            unfilled.append(index)
            continue
        runtime: List[str] = []
        type_field = memory.field(ops, 0, ptr, ops_overlay)
        image_type = None
        if type_field.runtime:
            runtime.append("ObjectType")
            image_type, type_note, type_doubt = _object_type_change(type_field, symbol_name, index)
            notes.append(type_note)
            _doubt(result, type_doubt)
        mask_field = memory.scalar(ops, 8 if wide else 4, 4, ops_overlay, f"OperationRegistration[{index}].Operations",
                                   notes, runtime, "Operations")
        result.operations.append(ObOperation(
            index=index,
            object_type=_object_type(type_field, symbol_name),
            object_type_field=type_field,
            object_type_image=image_type,
            operations=mask_field,
            pre=memory.field(ops, 16 if wide else 8, ptr, ops_overlay),
            post=memory.field(ops, 24 if wide else 12, ptr, ops_overlay),
            runtime=runtime,
            conditional=moved or ("" if index < certain else
                                  f"entry {index} is used only if OperationRegistrationCount is more than {index} "
                                  "when the callbacks are registered (the count is also set at run time)"),
            address=entry_address,
        ))
