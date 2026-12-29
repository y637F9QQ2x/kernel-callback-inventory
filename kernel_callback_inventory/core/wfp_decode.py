"""FWPS_CALLOUT0 to FWPS_CALLOUT3 decoders (``fwpsk.h``).

All four revisions share one layout; only the function-pointer types differ::

    GUID calloutKey                       0 / 0
    UINT32 flags                         16 / 16
    classifyFn                           24 / 20
    notifyFn                             32 / 24
    flowDeleteFn                         40 / 28
    size                                 48 / 32   (64-bit / 32-bit pointers)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .byte_reader import ByteReader
from .memory import Memory, runtime_note
from .model import ArgValue, Field, fit
from .ntstructs import format_guid

__all__ = ["WfpCallout", "callout_flag_names", "decode_wfp_callout"]

_CALLOUT_FLAGS = (
    (0x01, "FWP_CALLOUT_FLAG_CONDITIONAL_ON_FLOW"),
    (0x02, "FWP_CALLOUT_FLAG_ALLOW_OFFLOAD"),
    (0x04, "FWP_CALLOUT_FLAG_ENABLE_COMMIT_ADD_NOTIFY"),
    (0x08, "FWP_CALLOUT_FLAG_ALLOW_MID_STREAM_INSPECTION"),
    (0x10, "FWP_CALLOUT_FLAG_ALLOW_RECLASSIFY"),
    (0x40, "FWP_CALLOUT_FLAG_ALLOW_RSC"),
    (0x80, "FWP_CALLOUT_FLAG_ALLOW_L2_BATCH_CLASSIFY"),
    (0x100, "FWP_CALLOUT_FLAG_ALLOW_USO"),
    (0x200, "FWP_CALLOUT_FLAG_ALLOW_URO"),
)
_KNOWN_CALLOUT_FLAGS = sum(bit for bit, _name in _CALLOUT_FLAGS)


def callout_flag_names(flags: int) -> List[str]:
    names = [name for bit, name in _CALLOUT_FLAGS if flags & bit]
    rest = flags & ~_KNOWN_CALLOUT_FLAGS
    if rest:
        names.append(f"{rest:#x}")
    return names


@dataclass
class WfpCallout:
    address: int
    version: int
    key: Optional[str]
    flags: int
    flag_names: List[str]
    classify: Field
    notify: Field
    flow_delete: Field
    notes: List[str] = field(default_factory=list)
    #: False when code stores ``flags`` at run time from a value that is not resolved (``flag_names`` is
    #: then ``["unresolved"]`` and ``flags`` is not a fact).
    flags_resolved: bool = True
    #: The fields code stores at run time (``calloutKey``, ``flags``).
    runtime: List[str] = field(default_factory=list)
    #: The key in the image when ``key`` is a different key code stores at run time (``None`` otherwise): which
    #: of the two the callout is registered with is not known, so both are identities of the registration.
    image_key: Optional[str] = None
    #: Values that may or may not apply (the key set at run time and the image key); listed as unresolved.
    uncertain: List[str] = field(default_factory=list)
    #: The decoded ``flags`` field (``flag_names`` is ``["unresolved"]`` when its run-time value is not resolved).
    flags_field: Field = field(default_factory=lambda: Field(0))


_ZERO_GUID = "{00000000-0000-0000-0000-000000000000}"


def _callout_key(memory: Memory, reader: ByteReader, overlay: Dict[int, List[Tuple[int, ArgValue]]],
                 notes: List[str], uncertain: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """``(calloutKey, image key)``: the key including the values code stores into it at run time.

    A key that code writes completely with constants is the run-time key; when the image
    holds another non-zero key, that one is returned too (whether the stores run before
    the registration is not known, so neither is dropped; a note names both and it is
    listed in ``uncertain``).  A key that code writes only in part, or with values that
    are not resolved, is unknown (``None``, with a note): mixing run-time bytes with the
    image bytes could name the wrong callout.
    """
    start = reader.base
    covered = set()
    for where, entries in overlay.items():
        for width, _value in entries:
            covered.update(range(max(where, start), min(where + width, start + 16)))
    static = format_guid(reader.bytes(0, 16), memory.little)
    if not covered:
        return static, None
    halves = [memory.field(reader, offset, 8, overlay) for offset in (0, 8)]
    if len(covered) == 16 and all(half.value is not None for half in halves):
        order = "little" if memory.little else "big"
        stored = format_guid(b"".join(fit(half.value or 0, 8).to_bytes(8, order) for half in halves), memory.little)
        if static in (stored, _ZERO_GUID):
            # The image holds no other key (all zero, or the same one): nothing is dropped.
            notes.append("calloutKey is set at run time; the run-time value is shown")
            return stored, None
        note = (f"calloutKey is set at run time; the run-time value is shown ({stored}) and the image holds {static}; "
                "whether those stores run before the registration is not known, so both keys pair with an "
                "unregistration, and one that names only one of them leaves the pairing undetermined")
        notes.append(note)
        uncertain.append(note)
        return stored, static
    why = "; ".join(half.explain() for half in halves if half.value is None and half.explain())
    notes.append(f"calloutKey is set at run time and is not resolved ({why or f'{len(covered)} of its 16 bytes are written'}); "
                 "it is not shown and cannot be matched with an unregistration")
    if static == _ZERO_GUID:
        notes.append("calloutKey is all zero in the image (probably filled at run time)")
    return None, None


def decode_wfp_callout(memory: Memory, address: int, version: int) -> WfpCallout:
    """Decode the FWPS_CALLOUT<version> at ``address`` (``version`` 0 to 3).

    A callout that is unreadable, or that is all zero in the image with nothing the
    analysis sees filling it (a structure filled at run time by a copy or through a
    pointer that is not a constant), is a :class:`ParseError`: its callbacks are
    unknown, never decoded as NULL.
    """
    if version not in (0, 1, 2, 3):
        raise ValueError(f"unknown FWPS_CALLOUT revision {version!r}")
    wide = memory.pointer_size == 8
    where = f"FWPS_CALLOUT{version}@{address:#x}"
    size = 48 if wide else 32
    reader = memory.reader(address, size, where)
    overlay = memory.overlay(address, size)
    memory.require_filled(reader, overlay, f"the FWPS_CALLOUT{version}")
    notes: List[str] = []
    uncertain: List[str] = []
    key, image_key = _callout_key(memory, reader, overlay, notes, uncertain)
    flags_field = memory.field(reader, 16, 4, overlay)
    flags = flags_field.value or 0
    flag_names = callout_flag_names(flags)
    if not flags_field.resolved:
        flag_names = ["unresolved"]
        notes.append(f"flags {flags_field.explain()}; shown as unresolved")
    elif flags_field.runtime:
        notes.append(runtime_note(flags_field, "flags") or "")
    key_runtime = any(memory.field(reader, offset, 8, overlay).runtime for offset in (0, 8))
    ptr = memory.pointer_size
    classify = memory.field(reader, 24 if wide else 20, ptr, overlay)
    notify = memory.field(reader, 32 if wide else 24, ptr, overlay)
    flow_delete = memory.field(reader, 40 if wide else 28, ptr, overlay)
    if classify.source == "static" and not classify.value:
        notes.append("classifyFn is NULL in the image and no code the analysis sees stores into it "
                     "(FwpsCalloutRegister requires it)")
    if key == _ZERO_GUID:
        notes.append("calloutKey is all zero in the image (probably filled at run time)")
        key = None
    return WfpCallout(address, version, key, flags, flag_names, classify, notify, flow_delete, notes,
                      flags_resolved=flags_field.resolved,
                      runtime=[name for name, runs in (("calloutKey", key_runtime), ("flags", flags_field.runtime))
                               if runs], image_key=image_key, uncertain=uncertain, flags_field=flags_field)
