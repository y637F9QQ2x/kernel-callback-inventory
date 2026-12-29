"""Small NT structures shared by the decoders: GUID, UNICODE_STRING, OBJECT_ATTRIBUTES, C strings.

Layouts follow the public Windows Driver Kit headers (``ntdef.h``, ``guiddef.h``,
``wdm.h``) for 32-bit and 64-bit pointers.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from .errors import LimitError, ParseError
from .memory import MAX_STRING_INITS, Memory
from .model import ArgValue, Field

__all__ = [
    "MAX_STRING_BYTES",
    "clean_import_name",
    "empty_altitude_note",
    "format_guid",
    "read_ascii_z",
    "read_guid",
    "read_object_attributes_name",
    "read_unicode_string",
    "read_utf16_z",
    "resolved_field",
    "runtime_text_note",
    "symbol_label",
]

#: Longest string (in bytes) decoded from a UNICODE_STRING or a NUL-terminated buffer.
MAX_STRING_BYTES = 1024
_CHUNK = 64

SymbolName = Optional[Callable[[int], Optional[str]]]


def format_guid(data: bytes, little: bool = True) -> str:
    """``{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}`` from the 16 bytes of a GUID."""
    if not isinstance(data, (bytes, bytearray)) or len(data) != 16:
        raise ParseError("a GUID is 16 bytes")
    order = "little" if little else "big"
    data1 = int.from_bytes(data[0:4], order)
    data2 = int.from_bytes(data[4:6], order)
    data3 = int.from_bytes(data[6:8], order)
    tail = bytes(data[8:16]).hex().upper()
    return f"{{{data1:08X}-{data2:04X}-{data3:04X}-{tail[:4]}-{tail[4:]}}}"


def read_guid(memory: Memory, address: int, where: str = "GUID") -> str:
    """The GUID at ``address``; one that code writes at run time is a :class:`ParseError` (not the image value)."""
    data = memory.read(address, 16, where)
    memory.require_static(address, 16, where)
    return format_guid(data, memory.little)


def _decode_utf16(raw: bytes, little: bool) -> str:
    return raw.decode("utf-16-le" if little else "utf-16-be", errors="replace")


def resolved_field(memory: Memory, reader, offset: int, width: int, where: str, name: str,
                   runtime: Optional[List[str]] = None) -> int:
    """The value a field holds, run-time stores included (see :meth:`Memory.field`).

    A field whose run-time value is not resolved raises :class:`ParseError` that says
    so (its static bytes are never passed off as the value).  A field set by run-time
    stores appends its name to ``runtime``, so the caller can mark the result.
    """
    value: Field = memory.field(reader, offset, width, memory.overlay(reader.base, len(reader)))
    if value.value is None:
        raise ParseError(f"{name} is set at run time and is not resolved (it {value.explain()})", where)
    if value.runtime and runtime is not None:
        runtime.append(name)
    return value.value


def read_unicode_string(memory: Memory, address: int, where: str = "UNICODE_STRING",
                        runtime: Optional[List[str]] = None, required: bool = False) -> str:
    """The text of the UNICODE_STRING at ``address`` (``Length`` bytes of ``Buffer``).

    ``Length``, ``MaximumLength`` and ``Buffer`` include the values code stores into
    them at run time (each such field is appended to ``runtime``); one whose run-time
    value is not resolved is a :class:`ParseError`.  A UNICODE_STRING that code fills
    with ``RtlInitUnicodeString`` (see :meth:`Memory.set_string_inits`) is the source
    string of that call (``"RtlInitUnicodeString"`` is appended to ``runtime``), never
    the zero bytes in the image.  With ``required``, a UNICODE_STRING that is all zero
    in the image and that no code the analysis sees fills is a :class:`ParseError`
    (its value is unknown, not empty).  A ``Length`` over :data:`MAX_STRING_BYTES` is a
    :class:`ParseError` (no silent truncation); an odd ``Length`` drops the dangling
    byte, as the kernel's string routines do.
    """
    size = 16 if memory.pointer_size == 8 else 8
    lost = len(memory.losses)
    reader = memory.reader(address, size, where)
    inits = memory.string_inits(address)
    if inits:
        return _initialized_text(memory, address, size, inits, where, runtime)
    if required:
        memory.require_filled(reader, memory.overlay(address, size), "the UNICODE_STRING")
    stored: List[str] = []  # the fields of this UNICODE_STRING set at run time (they explain a rejection)
    length = resolved_field(memory, reader, 0, 2, where, "UNICODE_STRING.Length", stored)
    maximum = resolved_field(memory, reader, 2, 2, where, "UNICODE_STRING.MaximumLength", stored)
    buffer = resolved_field(memory, reader, 8 if memory.pointer_size == 8 else 4, memory.pointer_size, where,
                            "UNICODE_STRING.Buffer", stored)
    if runtime is not None:
        runtime.extend(stored)
    why = f" ({', '.join(stored)} set at run time)" if stored else ""
    if length > MAX_STRING_BYTES:
        raise ParseError(f"UNICODE_STRING.Length {length} exceeds {MAX_STRING_BYTES} bytes{why}", where)
    if maximum and length > maximum:
        raise ParseError(f"UNICODE_STRING.Length {length} exceeds MaximumLength {maximum}{why}", where)
    if length == 0:
        return ""
    if not buffer:
        raise ParseError(f"UNICODE_STRING.Buffer is NULL{why}", where)
    try:
        raw = memory.read(buffer, length & ~1, f"{where}.Buffer")
    except ParseError as exc:
        if not why or isinstance(exc, LimitError):  # a used-up budget stays a LimitError, said as it is
            raise
        raise ParseError(f"{exc.message}{why}", exc.where) from None
    if len(memory.losses) == lost:
        # Once the stores into this string could not all be read, the caller marks the text as uncertain anyway
        # (and the loss is reported once); a second fetch for the Buffer would only repeat that loss.
        memory.require_static(buffer, length & ~1, f"{where}.Buffer")
    return _decode_utf16(raw, memory.little)


def _initialized_text(memory: Memory, address: int, size: int, inits: List[ArgValue], where: str,
                      runtime: Optional[List[str]]) -> str:
    """The text ``RtlInitUnicodeString`` puts into the UNICODE_STRING at ``address``.

    Every call must pass a constant source and all of them the same text; anything
    else (a source that is not resolved, different texts, direct stores as well, more
    than :data:`MAX_STRING_INITS` calls) leaves the value unresolved: a :class:`ParseError`.
    A NULL source is the empty string, as in the kernel routine.
    """
    subject = "the UNICODE_STRING is set at run time"
    if len(inits) > MAX_STRING_INITS:
        raise ParseError(f"{subject} by at least {len(inits)} RtlInitUnicodeString calls (more than "
                         f"{MAX_STRING_INITS} are not followed); its value is not resolved", where)
    if memory.overlay(address, size):
        raise ParseError(f"{subject} both by RtlInitUnicodeString and by direct stores; its value is not resolved",
                         where)
    texts: Dict[str, None] = {}
    for source in inits:
        if source.kind != "const":
            raise ParseError(f"{subject} by RtlInitUnicodeString from a source that is not resolved "
                             f"({source.describe()}); its value is not known", where)
        texts[read_utf16_z(memory, source.value, f"{where} (RtlInitUnicodeString source)")
              if source.value else ""] = None
    if len(texts) > 1:
        shown = ", ".join(repr(text) for text in list(texts)[:4]) + (", ..." if len(texts) > 4 else "")
        raise ParseError(f"{subject} by RtlInitUnicodeString to {len(texts)} different strings ({shown}); which "
                         "one is registered is not resolved", where)
    if runtime is not None:
        runtime.append("RtlInitUnicodeString")
    (text,) = texts
    return text


def empty_altitude_note(api: str) -> str:
    """The note for an altitude that is the empty string (both registration routines need a non-empty one)."""
    return f"Altitude is empty ({api} requires a non-empty altitude and rejects this registration)"


def _read_some(memory: Memory, address: int, length: int, unit: int, where: str) -> bytes:
    """Up to ``length`` bytes at ``address``: the whole chunk, or as many ``unit``-sized pieces as are readable.

    A string near the end of a segment must not fail only because a whole chunk
    past its terminator is unreadable.  Raises :class:`ParseError` when not even
    one unit is readable.
    """
    try:
        return memory.read(address, length, where)
    except ParseError:
        pass
    collected = bytearray()
    while len(collected) < length:
        try:
            collected += memory.read(address + len(collected), unit, where)
        except ParseError:
            if not collected:
                raise
            break
    return bytes(collected)


def read_utf16_z(memory: Memory, address: int, where: str = "wide string") -> str:
    """A NUL-terminated UTF-16 string of at most :data:`MAX_STRING_BYTES` bytes."""
    collected = bytearray()
    while len(collected) < MAX_STRING_BYTES:
        chunk = _read_some(memory, address + len(collected), _CHUNK, 2, where)
        if len(chunk) < 2:
            break
        for index in range(0, len(chunk) - 1, 2):
            unit = chunk[index:index + 2]
            if unit == b"\x00\x00":
                memory.require_static(address, len(collected) + 2, where)
                return _decode_utf16(bytes(collected), memory.little)
            collected += unit
        if len(chunk) < _CHUNK:
            break
    raise ParseError(f"no terminating NUL within {MAX_STRING_BYTES} readable bytes", where)


def read_ascii_z(memory: Memory, address: int, where: str = "string", limit: int = 256) -> str:
    """A NUL-terminated byte string (Latin-1, non-printable bytes escaped) of at most ``limit`` bytes."""
    collected = bytearray()
    while len(collected) < limit:
        want = min(_CHUNK, limit - len(collected))
        chunk = _read_some(memory, address + len(collected), want, 1, where)
        end = chunk.find(b"\x00")
        if end >= 0:
            collected += chunk[:end]
            memory.require_static(address, len(collected) + 1, where)
            return "".join(chr(b) if 0x20 <= b < 0x7F else f"\\x{b:02x}" for b in collected)
        collected += chunk
        if len(chunk) < want:
            break
    raise ParseError(f"no terminating NUL within {limit} readable bytes", where)


def read_object_attributes_name(memory: Memory, address: int, where: str = "OBJECT_ATTRIBUTES",
                                runtime: Optional[List[str]] = None) -> str:
    """``ObjectName`` of the OBJECT_ATTRIBUTES at ``address`` (run-time stores included, as for strings)."""
    wide = memory.pointer_size == 8
    size = 48 if wide else 24
    reader = memory.reader(address, size, where)
    length = resolved_field(memory, reader, 0, 4, where, "OBJECT_ATTRIBUTES.Length", runtime)
    if length != size:
        raise ParseError(f"OBJECT_ATTRIBUTES.Length is {length}, expected {size}", where)
    name = resolved_field(memory, reader, 16 if wide else 8, memory.pointer_size, where,
                          "OBJECT_ATTRIBUTES.ObjectName", runtime)
    if not name:
        raise ParseError("OBJECT_ATTRIBUTES.ObjectName is NULL", where)
    # ``required``: an ObjectName UNICODE_STRING that is all zero in the image is filled at run time (by a copy),
    # so its value is unknown, never the empty string.
    text = read_unicode_string(memory, name, f"{where}.ObjectName", runtime, required=True)
    if not text:
        raise ParseError("OBJECT_ATTRIBUTES.ObjectName is an empty string (an object name cannot be empty)", where)
    return text


def runtime_text_note(memory: Memory, label: str, runtime: List[str], read: Callable[[], str],
                      shown: str) -> Tuple[str, bool]:
    """``(note, whether the image holds another text)`` for a text that code sets at run time.

    The single wording of every run-time text (an Altitude, a callback object name):
    ``runtime`` lists the fields set at run time, ``shown`` is the run-time text and
    ``read`` reads the text again inside :meth:`Memory.static_view`, so it returns the
    image text.  When the image holds another readable text the note names it (it is
    never dropped without a word) and the caller marks the shown text; when the image
    holds none (all zero, filled only at run time) or the same text, nothing is dropped.
    """
    fields = ", ".join(dict.fromkeys(runtime))
    with memory.static_view():
        try:
            image: Optional[str] = read()
        except ParseError:
            image = None
    if image is None or image == shown:
        return f"{label} is set at run time ({fields}); the run-time value is shown", False
    return (f"{label} is set at run time ({fields}); the run-time value {shown!r} is shown and the image holds "
            f"{image!r}; whether those stores run before the registration is not known"), True


def clean_import_name(name: str) -> str:
    """``name`` without import decorations (``__imp_`` prefix, ``@IAT`` and x86 ``@N`` suffixes)."""
    text = name.strip()
    x86 = False
    if text.startswith("__imp_"):
        text = text[len("__imp_"):]
        x86 = True
    if text.endswith("@IAT"):
        text = text[:-len("@IAT")]
    head, sep, tail = text.rpartition("@")
    if sep and head and tail.isdigit():
        text = head
        x86 = True
    if x86 and text.startswith("_") and len(text) > 1:
        text = text[1:]
    return text


def symbol_label(symbol_name: SymbolName, address: Optional[int]) -> Optional[str]:
    """The cleaned name of the symbol at ``address``, or ``None``."""
    if symbol_name is None or address is None:
        return None
    try:
        name = symbol_name(address)
    except Exception:  # a name lookup is decoration only
        return None
    if not isinstance(name, str) or not name.strip():
        return None
    return clean_import_name(name)
