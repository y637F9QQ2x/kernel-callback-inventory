"""Bounded access to the analysed image through caller-supplied callbacks.

The core never reads files.  The caller passes ``read(address, length) -> bytes``
(Binary Ninja's ``BinaryView.read``) and, optionally,
``stores(address, length) -> iterable of (address, width, ArgValue)``: the
values code stores into a structure at run time.  Every read is size-capped and
counted against a per-analysis byte budget; a short or failed read raises
:class:`~.errors.ParseError`.  Run-time stores that cannot be read or that exceed
:data:`MAX_STORES` are recorded in :attr:`Memory.losses` so that the analysis can
report them; they are never dropped silently.  The ``stores`` callback itself
reports data it could not read (a failed read of the code, a cap) by yielding a
:class:`StoreLoss` among its entries; it becomes a loss of the same kind.
"""

from __future__ import annotations

import bisect
import contextlib
import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from .byte_reader import ByteReader
from .errors import LimitError, ParseError
from .model import ArgValue, Field, fit

__all__ = ["MAX_READ", "MAX_STORE_WIDTH", "MAX_STRING_INITS", "PAGE", "READ_BUDGET", "Memory", "StoreLoss", "Writable",
           "control_note", "label_note", "runtime_note", "viable"]

#: Largest single read a decoder may request.
MAX_READ = 64 * 1024
#: Total bytes one analysis may read through one :class:`Memory`.
READ_BUDGET = 64 * 1024 * 1024
#: Most runtime stores considered per structure.
MAX_STORES = 4096
#: Widest run-time store considered when looking for stores that overlap a field (an AVX-512 store).
MAX_STORE_WIDTH = 64
#: Most ``RtlInitUnicodeString`` calls considered for one UNICODE_STRING (more make its value unresolved).
MAX_STRING_INITS = 16
#: Most :class:`StoreLoss` entries taken from one ``stores`` call (beyond the :data:`MAX_STORES` stores).
MAX_STORE_LOSSES = 16
#: Writability is checked at the first and last byte of a read range and at every page boundary inside it (segments
#: and their permissions change only at page boundaries), so a range that crosses into another segment is judged by
#: that segment too.
PAGE = 0x1000


@dataclass(frozen=True)
class StoreLoss:
    """An entry of the ``stores`` callback that reports run-time store data it could not read.

    ``cancelled``: the caller cancelled the analysis while the stores were searched.  The
    :class:`Memory` then records one loss, never calls ``stores`` again (so a cancel is
    reported once, not once per structure) and sets :attr:`Memory.cancel_seen`, which the
    analysis checks before every call site.
    """

    message: str
    cancelled: bool = False


def runtime_note(value: Field, label: str) -> Optional[str]:
    """The note that says a scalar field is not a plain image fact (``None`` for a plain static field).

    The single wording of every non-callback field that code writes at run time: an
    unresolved value says why it is unknown; a resolved one says that it is the run-time
    value and what the image holds, so the image value is never dropped without a word.
    """
    if value.value is None:
        explained = value.explain()
        return f"{label} {explained}" if explained else None
    if not value.runtime:
        return None
    image = "" if value.static is None else f" (the image holds {value.static:#x})"
    return f"{label} is set to {value.value:#x} at run time{image}; the run-time value is shown"

def viable(value: Field, label: str, rejects: Callable[[int], Optional[str]], notes: List[str],
           render: Callable[[int], str] = hex) -> Optional[Tuple[int, ...]]:
    """:meth:`Field.possible` without an IMAGE value that the kernel rejects; the single place such a value is dropped.

    A control value (an array count, an array pointer, a structure version) that code sets
    at run time is followed both ways (:meth:`Field.possible`), but an image value under
    which the registration cannot succeed (``rejects(value)`` returns why: a count of 0, a
    NULL array, a version the API does not accept) is no alternative: the call fails with
    it, so its callbacks are registered only under the run-time value.  Such a value is
    named in ``notes`` (never dropped without a word) and left out, so it neither makes the
    entries conditional nor becomes a doubt.  The run-time value (the first) is always
    kept; a field with one possible value is returned as it is.  ``render`` writes a value
    in the note (default: hexadecimal).
    """
    values = value.possible()
    if values is None or len(values) < 2:
        return values
    kept = [values[0]]
    for image in values[1:]:
        reason = rejects(image)
        if reason:
            notes.append(f"{label} holds {render(image)} in the image, which {reason}; only the run-time value "
                         f"{render(values[0])} is followed")
        else:
            kept.append(image)
    return tuple(kept)


def control_note(value: Field, label: str, consequence: str,
                 values: Optional[Tuple[int, ...]] = None) -> Optional[str]:
    """The note for a field that decides what else is decoded and may hold more than one value; else ``None``.

    The single wording of every array count, array pointer, terminator and key that code
    sets at run time to a value other than the image bytes (see :meth:`Field.possible`):
    it names both values and ``consequence`` (what is listed because of them), so the
    image value is never dropped without a word and neither value is shown as the fact.
    ``values``: the values that remain possible after :func:`viable` (default: every one).
    """
    values = value.possible() if values is None else values
    if values is None or len(values) < 2:
        return None
    stored, image = values[0], values[1]
    return (f"{label} is set to {stored:#x} at run time and holds {image:#x} in the image; whether that store runs "
            f"before the registration (or at all) is not known, so {consequence}")


def label_note(value: Field, label: str, name: Callable[[int], str], consequence: str) -> Optional[str]:
    """The doubt for a field that LABELS callbacks (a major function, a context type) and may hold two values.

    The single wording of every such label that code sets at run time to a value other
    than the image's: both names are given, so neither the image value nor the stored one
    is shown as the fact (the caller records it as a doubt: an unresolved item and a
    warning).  ``None`` when the field holds one possible value.
    """
    values = value.possible()
    if values is None or len(values) < 2:
        return None
    stored, image = values[0], values[1]
    return (f"{label} is set to {name(stored)} at run time and holds {name(image)} in the image; whether that store "
            f"runs before the registration (or at all) is not known, so {consequence}")


Reader = Callable[[int, int], Any]
Stores = Optional[Callable[[int, int], Iterable[Any]]]
#: ``writable(address)``: whether the image memory at ``address`` may be written at run time (``None``: not known).
Writable = Optional[Callable[[int], Optional[bool]]]


class Memory:
    """The image as seen by the decoders: bounded reads plus runtime-store overlays."""

    def __init__(self, read: Reader, *, pointer_size: int = 8, little: bool = True, stores: Stores = None,
                 budget: int = READ_BUDGET, writable: Writable = None) -> None:
        if not callable(read):
            raise TypeError("Memory needs a read(address, length) callable")
        if pointer_size not in (4, 8):
            raise ValueError("pointer_size must be 4 or 8")
        self._read = read
        self._stores = stores
        self.pointer_size = pointer_size
        self.little = bool(little)
        self._budget = int(budget)
        self.bytes_read = 0
        #: Run-time store data that was lost (a failed stores callback, the :data:`MAX_STORES` cap).
        self.losses: List[str] = []
        self._overlays: Dict[Tuple[int, int], Dict[int, List[Tuple[int, ArgValue]]]] = {}
        self._string_inits: Dict[int, List[ArgValue]] = {}
        self._init_addresses: List[int] = []
        self._writable = writable
        self._writable_cache: Dict[int, Optional[bool]] = {}
        #: The open :meth:`trace` lists; every successful :meth:`read` is appended to each of them.
        self._traces: List[List[Tuple[int, int]]] = []
        #: Inside :meth:`static_view`: no run-time store or ``RtlInitUnicodeString`` call is applied.
        self._static_only = False
        #: Set when the ``stores`` callback reported a cancel (:class:`StoreLoss` ``cancelled``): no store is searched
        #: after it, and the analysis stops before its next call site.
        self.cancel_seen = False

    @contextlib.contextmanager
    def static_view(self) -> Iterator["Memory"]:
        """Read the image bytes alone inside the block: no run-time store or string initialisation applies.

        The single way a decoder learns what the image holds for a value that code sets at
        run time (an Altitude, a callback object name), so that the note under the shown
        run-time value can name the image value instead of dropping it.
        """
        previous = self._static_only
        self._static_only = True
        try:
            yield self
        finally:
            self._static_only = previous

    # provenance

    @property
    def knows_writability(self) -> bool:
        """Whether the caller said which image memory may be written at run time."""
        return self._writable is not None

    def writable_at(self, address: int) -> Optional[bool]:
        """Whether the image memory at ``address`` may be written at run time (``None``: not known).

        The single provenance check of every decoded structure and string: a value read
        from writable memory is the image value plus the stores the analysis sees, and
        code it does not follow may still change it.  A failing callback is ``None``
        (unknown) and a recorded loss.  Answers are memoized per address.
        """
        if self._writable is None:
            return None
        if address in self._writable_cache:
            return self._writable_cache[address]
        try:
            answer = self._writable(address)
        except Exception as exc:
            self.losses.append(f"whether the memory at {address:#x} is writable could not be read ({exc}); its "
                               "values are marked as possibly changed at run time")
            answer = None
        answer = answer if isinstance(answer, bool) else None
        self._writable_cache[address] = answer
        return answer

    @contextlib.contextmanager
    def trace(self) -> Iterator[List[Tuple[int, int]]]:
        """Collect the ``(address, length)`` of every image read made inside the block.

        The provenance of a shown value is the provenance of every byte read to produce it
        (a string's UNICODE_STRING and its Buffer, an OBJECT_ATTRIBUTES and the ObjectName it
        points to): the analysis checks the writability of each traced range through
        :meth:`ranges_writable`, never only of the outer structure.
        """
        ranges: List[Tuple[int, int]] = []
        self._traces.append(ranges)
        try:
            yield ranges
        finally:
            self._traces[:] = [open_ranges for open_ranges in self._traces if open_ranges is not ranges]

    def ranges_writable(self, ranges: Iterable[Tuple[int, int]]) -> Optional[bool]:
        """Whether any byte of ``ranges`` may be written at run time: True, False (all read-only) or None.

        The single verdict over several reads: True when one range is writable, else None
        when the writability of one is not known, else False.  The first and last byte of
        each range and every :data:`PAGE` boundary inside it are checked (memoized per
        address), so a range whose middle lies in another segment is judged by it too.  A
        range is at most :data:`MAX_READ` bytes, so this is at most 18 checks per range.
        """
        state: Optional[bool] = False
        addresses: List[int] = []
        for start, length in ranges:
            last = start + max(length, 1) - 1
            addresses.append(start)
            addresses += range((start // PAGE + 1) * PAGE, last + 1, PAGE)[:MAX_READ // PAGE + 1]
            addresses.append(last)
        for address in dict.fromkeys(a for a in addresses if a > 0):
            answer = self.writable_at(address)
            if answer is True:
                return True
            if answer is None:
                state = None
        return state

    def require_static(self, address: int, length: int, where: str) -> None:
        """Raise :class:`ParseError` when code the analysis sees stores into ``[address, address + length)``.

        The single check of every byte range shown as text (a string, a GUID): such text is
        not the image bytes at run time, and its run-time bytes are not assembled, so it is
        unresolved (never the image text shown as a fact).  It applies whenever the range
        is not verified read-only (code cannot store into read-only memory): without the
        caller's writability information the memory counts as possibly writable, so a
        store the analysis sees always makes the text unresolved.
        """
        if length <= 0 or self._stores is None or self._static_only or self.writable_at(address) is False:
            return
        if self.overlay(address, length):
            raise ParseError(f"the {length} bytes at {address:#x} are written at run time by code the analysis "
                             "sees; the text is not resolved", where)

    # RtlInitUnicodeString calls

    def set_string_inits(self, inits: Iterable[Tuple[int, ArgValue]]) -> None:
        """Record the UNICODE_STRINGs that code fills at run time with ``RtlInitUnicodeString``.

        ``inits`` holds ``(DestinationString address, SourceString argument)`` pairs.
        Such a call is not a store the overlay sees, so without this record the
        structure's zero bytes in the image would be read as an empty string.  The
        table replaces any earlier one (one analysis, one table).
        """
        table: Dict[int, List[ArgValue]] = {}
        for entry in inits:
            try:
                destination, source = entry
            except (TypeError, ValueError):
                continue
            if isinstance(destination, int) and not isinstance(destination, bool) and destination > 0 and \
                    isinstance(source, ArgValue):
                table.setdefault(destination, []).append(source)
        self._string_inits = table
        self._init_addresses = sorted(table)

    def string_inits(self, address: int) -> List[ArgValue]:
        """The ``SourceString`` arguments of the ``RtlInitUnicodeString`` calls that fill ``address``."""
        if self._static_only:
            return []
        return list(self._string_inits.get(address, ()))

    def initialized_within(self, address: int, length: int) -> bool:
        """Whether an ``RtlInitUnicodeString`` call fills a UNICODE_STRING inside ``[address, address + length)``."""
        if self._static_only:
            return False
        index = bisect.bisect_left(self._init_addresses, address)
        return index < len(self._init_addresses) and self._init_addresses[index] < address + length

    # raw reads

    def read(self, address: int, length: int, where: str = "memory") -> bytes:
        """Exactly ``length`` bytes at ``address``, else :class:`ParseError`."""
        if not isinstance(address, int) or isinstance(address, bool) or address <= 0 or \
                address >= 1 << (8 * self.pointer_size):
            raise ParseError(f"invalid address {address!r}", where)
        if not isinstance(length, int) or length < 0 or length > MAX_READ:
            raise LimitError(f"read of {length!r} bytes exceeds the {MAX_READ}-byte limit", where)
        if self.bytes_read + length > self._budget:
            raise LimitError(f"the analysis read budget of {self._budget} bytes is used up", where)
        self.bytes_read += length
        try:
            data = self._read(address, length)
        except Exception as exc:  # the caller's reader failed: report it as unreadable data
            raise ParseError(f"cannot read {length} bytes at {address:#x}: {exc}", where) from None
        if not isinstance(data, (bytes, bytearray)) or len(data) < length:
            got = len(data) if isinstance(data, (bytes, bytearray)) else 0
            raise ParseError(f"only {got} of {length} bytes are readable at {address:#x}", where)
        for ranges in self._traces:
            ranges.append((address, length))
        return bytes(data[:length])

    def reader(self, address: int, length: int, where: str = "memory") -> ByteReader:
        return ByteReader(self.read(address, length, where), little=self.little, base=address, where=where)

    def ptr_at(self, reader: ByteReader, offset: int) -> int:
        return reader.uint(offset, self.pointer_size)

    # runtime stores

    def _fetch(self, start: int, length: int, span: str) -> Optional[List[Any]]:
        """The caller's stores into ``[start, start + length)`` (capped); ``None`` when the callback failed.

        :class:`StoreLoss` entries are taken out and recorded in :attr:`losses`.
        """
        if self.cancel_seen:
            return None  # the one cancel loss is recorded already; no store is searched after a cancel
        try:
            taken = list(itertools.islice(self._stores(start, length) or (),  # type: ignore[misc]
                                          MAX_STORES + 1 + MAX_STORE_LOSSES))
        except Exception as exc:  # the static bytes stand, and the loss is reported
            self.losses.append(f"the run-time stores into {span} could not be read ({exc}); the static bytes "
                               "are shown for every field of that structure")
            return None
        entries = [entry for entry in taken if not isinstance(entry, StoreLoss)]
        for entry in taken:
            if isinstance(entry, StoreLoss) and entry.cancelled:
                self.cancel_seen = True
                self.losses.append(f"the analysis was cancelled while the run-time stores into {span} were searched "
                                   f"({entry.message}); no later structure's run-time stores are read, so a field "
                                   "may show its static value")
            elif isinstance(entry, StoreLoss):
                self.losses.append(f"the run-time stores into {span} were not all read ({entry.message}); a field "
                                   "of that structure may show its static value")
        if len(entries) > MAX_STORES:
            entries = entries[:MAX_STORES]
            self.losses.append(f"at least {MAX_STORES + 1} run-time stores target {span}; only the first "
                               f"{MAX_STORES} were used, so a field value may be the static one")
        return entries

    def overlay(self, address: int, length: int) -> Dict[int, List[Tuple[int, ArgValue]]]:
        """Runtime stores that overlap ``[address, address + length)``, keyed by the store's address.

        A store that starts up to :data:`MAX_STORE_WIDTH` - 1 bytes before the structure
        and reaches into it (a vector store into an enclosing global) is included: its
        key is below ``address`` and :meth:`field` assembles the bytes it covers.
        """
        if self._static_only:
            return {}
        key = (address, length)
        cached = self._overlays.get(key)
        if cached is not None:
            return cached
        found: Dict[int, List[Tuple[int, ArgValue]]] = {}
        if self._stores is not None:
            span = f"{address:#x}..{address + length:#x}"
            entries = self._fetch(address, length, span)
            lead = min(MAX_STORE_WIDTH - 1, address - 1)
            if entries is not None and lead > 0:
                before = self._fetch(address - lead, lead, f"{address - lead:#x}..{address:#x} (just before {span})")
                # Only stores that start before the structure: the first query already returned the rest.
                entries.extend(entry for entry in before or ()
                               if isinstance(entry, tuple) and entry and isinstance(entry[0], int) and entry[0] < address)
            for entry in entries or ():
                try:
                    where, width, value = entry
                except (TypeError, ValueError):
                    continue
                if not isinstance(where, int) or not isinstance(width, int) or not isinstance(value, ArgValue):
                    continue
                if width <= 0 or not where < address + length or where + width <= address:
                    continue
                if width > MAX_STORE_WIDTH:
                    self.losses.append(f"a {width}-byte run-time store at {where:#x} into {span} is wider than "
                                       f"{MAX_STORE_WIDTH} bytes and was not used; the fields it covers may show "
                                       "their static value")
                    continue
                if value.kind == "const":  # the bytes the store writes, never a constant wider than the store
                    value = ArgValue("const", fit(value.value, width))
                found.setdefault(where, []).append((width, value))
        self._overlays[key] = found
        return found

    @staticmethod
    def unfilled(reader: ByteReader, overlay: Optional[Dict[int, List[Tuple[int, ArgValue]]]]) -> bool:
        """Whether the structure in ``reader`` is all zero in the image and no code stores into it.

        Such an entry (typically in ``.bss``) is filled at run time by code the
        analysis does not see (a copy or a loop), so its zero bytes are not the values
        the kernel receives.  Every array decoder checks entries through here and
        reports them as unknown instead of decoding zeros as facts.
        """
        return not overlay and not any(reader.bytes(0, len(reader)))

    def scalar(self, reader: ByteReader, offset: int, width: int,
               overlay: Optional[Dict[int, List[Tuple[int, ArgValue]]]], label: str, notes: List[str],
               runtime: Optional[List[str]] = None, key: Optional[str] = None) -> Field:
        """A non-callback field read through :meth:`field`, with its :func:`runtime_note` added to ``notes``.

        Every integer field the decoders show goes through here, so a value code stores at
        run time is never presented as a plain image fact: it leaves a note, and ``key``
        (else ``label``) is added to ``runtime``, the list of fields the report marks as
        set at run time.
        """
        value = self.field(reader, offset, width, overlay)
        note = runtime_note(value, label)
        if note is not None:
            notes.append(note)
        if value.runtime and runtime is not None:
            runtime.append(key or label)
        return value

    def require_filled(self, reader: ByteReader, overlay: Optional[Dict[int, List[Tuple[int, ArgValue]]]],
                       what: str) -> None:
        """Raise :class:`ParseError` when the structure in ``reader`` holds nothing the analysis can see.

        A structure that is all zero in the image, that no code stores into and that no
        ``RtlInitUnicodeString`` call fills is filled at run time in a way the analysis
        does not follow (a copy, a helper, a pointer held in a variable): its zero bytes
        are not the values the kernel receives, so decoding them as facts would drop the
        real values silently.  Every decoder of a registration header checks it here.
        """
        if self.unfilled(reader, overlay) and not self.initialized_within(reader.base, len(reader)):
            raise ParseError(f"{what} is all zero in the image and no code the analysis sees stores into it; it is "
                             "probably filled at run time (for example by a copy, or through a pointer that is not a "
                             "constant), so its values are unknown", reader.where)

    def field(self, reader: ByteReader, offset: int, width: int,
              overlay: Optional[Dict[int, List[Tuple[int, ArgValue]]]] = None) -> Field:
        """The field at ``offset``: its static value, unless code stores into it at run time.

        Every run-time store that overlaps the field counts, whatever its width: one
        of the field's own width decides the value, narrower constant stores that do
        not overlap each other are assembled over the static bytes, and anything else
        is ``runtime-ambiguous`` or ``runtime-partial`` (never silently ``static``).
        """
        static = reader.uint(offset, width)
        start = reader.base + offset
        end = start + width
        exact: Dict[ArgValue, None] = {}
        parts: Dict[Tuple[int, int, ArgValue], None] = {}
        if overlay:
            for where in range(start - MAX_STORE_WIDTH + 1, end):
                for size, value in overlay.get(where, ()):
                    if where == start and size == width:
                        exact[value] = None
                    elif size > 0 and where < end and where + size > start:
                        parts[(where, size, value)] = None
        if not exact and not parts:
            return Field(static, "static", at=start)
        if parts:
            stores = [(start, width, value) for value in exact] + list(parts)
            widths = tuple(sorted({size for _, size, _ in stores}))
            composed = self._compose(reader.bytes(offset, width), start, stores)
            if composed is not None:
                return Field(composed, "runtime-composed", static=static, widths=widths, at=start)
            candidates = tuple(dict.fromkeys(value for _, _, value in stores))
            return Field(None, "runtime-partial", static=static, candidates=candidates, widths=widths, at=start)
        if len(exact) > 1:
            return Field(None, "runtime-ambiguous", static=static, candidates=tuple(exact), at=start)
        (value,) = exact
        if value.kind == "const":
            return Field(fit(value.value, width), "runtime", static=static, at=start)
        if value.kind == "load":
            return Field(None, "runtime-load", value.value, static=static, at=start)
        return Field(None, "runtime-unknown", static=static, at=start)

    def _compose(self, raw: bytes, start: int, stores: List[Tuple[int, int, ArgValue]]) -> Optional[int]:
        """The field value after constant stores that do not overlap each other, else ``None``."""
        data = bytearray(raw)
        covered = set()
        order = "little" if self.little else "big"
        for where, size, value in stores:
            if value.kind != "const":
                return None
            span = set(range(where, where + size))
            if span & covered:
                return None
            covered |= span
            encoded = fit(value.value, size).to_bytes(size, order)
            for index, byte in enumerate(encoded):
                position = where + index - start
                if 0 <= position < len(data):
                    data[position] = byte
        return int.from_bytes(bytes(data), order)
