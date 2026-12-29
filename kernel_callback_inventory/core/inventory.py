"""Turn the call sites the adapter found into an inventory of registered callbacks."""

from __future__ import annotations

import contextlib
import itertools
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from .api_table import ApiSpec, role, spec_for
from .bounds import Bounded, at_least
from .errors import LimitError, ParseError, attempt, failure_reason
from .flt_decode import decode_flt_registration
from .memory import Memory
from .model import (FIELD_SOURCES, UNRESOLVED_RUNTIME, ArgValue, CallbackRef, CallSite, Field, Inventory, Registration,
                    Unregistration)
from .ntstructs import (empty_altitude_note, read_ascii_z, read_guid, read_object_attributes_name, read_unicode_string,
                        read_utf16_z, runtime_text_note)
from .ob_decode import decode_ob_registration, operation_names
from .pairing import pair
from .wfp_decode import decode_wfp_callout

__all__ = ["CONDITIONAL_KEY", "MAX_SITES", "MEMORY_KEY", "RUNTIME_KEY", "RUNTIME_TEXT", "STORES_KEY", "UNCERTAIN_TEXT",
           "UNRESOLVED", "UNRESOLVED_RUNTIME", "WRITABLE_SOURCE", "WRITABLE_TEXT", "analyze"]

#: Appended to a string read from the image when the run-time stores into it could not all be read.
UNCERTAIN_TEXT = "(image value; run-time stores not fully read)"
#: Appended to a string read from image memory that may be written at run time (writable or not known).
WRITABLE_TEXT = "(image value; writable memory, may change at run time)"
#: ``details`` key (of a registration or of one decoded array entry) that lists the fields whose shown value
#: code stores at run time (a note under the registration gives the image value).
RUNTIME_KEY = "SetAtRunTime"
#: Appended to a text that code sets at run time (a note gives the image text).
RUNTIME_TEXT = "(set at run time)"
#: ``details`` key of a decoded array entry that may not be part of the registration (its value says why).
CONDITIONAL_KEY = "Conditional"
#: ``details`` key that says whether the decoded structures lie in read-only or writable image memory (set
#: when the caller tells :class:`Memory` which memory is writable).
MEMORY_KEY = "ImageMemory"
#: :attr:`CallbackRef.source` of a callback read from image bytes that code may overwrite at run time.
WRITABLE_SOURCE = "image-writable"
#: ``details`` key of a registration whose structure was decoded while the run-time stores into it could not all be
#: read (a failed or capped search, a cancel): every value of it is an image value that code may change at run time.
STORES_KEY = "RunTimeStores"
#: The ``STORES_KEY`` value.
STORES_TEXT = ("not all read (the values shown are the image bytes plus the stores that were read; code may set "
               "others at run time)")
#: Why a callback (or an identity) of such a registration is only possible.
STORES_DOUBT = ("the run-time stores into its structure could not all be read, so code may set another value at run "
                "time")
#: Why the routine of a Ps* call whose Remove flag is not a constant is only a possible callback.
REMOVE_DOUBT = "the Remove flag is not a constant, so this call may remove the routine instead of registering it"
#: The ``MEMORY_KEY`` values.
_MEMORY_TEXT = MappingProxyType({True: "writable (the values shown may be changed at run time)", False: "read-only",
                                  None: "not known (the values shown may be changed at run time)"})

#: Most call sites analysed in one run.
MAX_SITES = 100_000
#: Most call sites looked at in one run, known APIs or not (each is O(1) work; more stops the first pass).
MAX_INPUT_SITES = 4 * MAX_SITES
#: Cancellation is polled every this many sites.
_POLL_EVERY = 64
#: Unknown-API warnings listed one by one before a single summary line.
_UNKNOWN_LISTED = 16
#: Prefix of the kernel's callback-object directory, used to recognise callback-object names.
CALLBACK_DIRECTORY = "\\callback\\"
#: Callback object names listed in one doubt about a global that several ExCreateCallback sites store into.
_NAMES_LISTED = 8

_BUGCHECK_REASONS = ("KbCallbackInvalid", "KbCallbackReserved1", "KbCallbackSecondaryDumpData", "KbCallbackDumpIo",
                     "KbCallbackAddPages", "KbCallbackSecondaryMultiPartDumpData", "KbCallbackRemovePages",
                     "KbCallbackTriageDumpData")
_THREAD_NOTIFY_TYPES = ("PsCreateThreadNotifyNonSystem", "PsCreateThreadNotifySubsystems")
_PROCESS_NOTIFY_TYPES = ("PsCreateProcessNotifySubsystems",)
#: ``details`` labels that hold a text read through an argument pointer (never the raw pointer itself).
_TEXT_LABELS = ("Altitude", "Component", "SettingGuid")

SymbolName = Optional[Callable[[int], Optional[str]]]
Cancelled = Optional[Callable[[], bool]]


#: Groups whose registrations and unregistrations both name the callback routine itself.
ROUTINE_GROUPS = ("process", "thread", "image")


def value_identity(arg: ArgValue) -> Optional[Tuple[str, Any]]:
    """The pairing identity of a routine or record argument, used by both sides of a pair.

    ``("const", address)`` for a constant address, ``("load", global)`` for a value loaded
    from a global; anything else has no identity.  Pairing never compares the two kinds
    with each other (a value loaded from a global may or may not be that constant).
    """
    if arg.kind in ("const", "load") and arg.value:
        return (arg.kind, arg.value)
    return None


def _mark_runtime(details: Dict[str, Any], fields: Iterable[str]) -> Dict[str, Any]:
    """Add :data:`RUNTIME_KEY` to ``details`` when any of ``fields`` is set at run time; the single marker."""
    listed = list(dict.fromkeys(fields))
    if listed:
        details[RUNTIME_KEY] = listed
    return details


#: The single per-element guard (shared with pairing) and its wording; see :mod:`.errors`.
_attempt = attempt
_reason = failure_reason

#: How a decoded flags list, operations mask, context Size or PoolTag whose run-time value is not resolved is shown
#: (the scalars ``Version`` and ``OperationRegistrationCount`` use :data:`UNRESOLVED_RUNTIME`).  Both go through
#: :func:`_show`, which always lists the field under the registration's unresolved items.
UNRESOLVED = "unresolved"


def _show(details: Dict[str, Any], key: str, value: Field, render: Callable[[int], Any], runtime: List[str],
          unresolved: Optional[List[str]] = None, consequence: str = "", label: str = "",
          unknown: Any = UNRESOLVED_RUNTIME) -> None:
    """Show one decoded field under ``details[key]``; the single place a decoded scalar or callback is rendered.

    A field that code sets at run time is listed in ``runtime`` (the entry's
    :data:`RUNTIME_KEY`, once), and one whose run-time value is not resolved is shown as
    ``unknown`` (:data:`UNRESOLVED_RUNTIME`, or :data:`UNRESOLVED` for the fields listed
    there; never as its image value, a fallback or ``None``, which would read as a NULL
    pointer) and, when ``unresolved`` is given, listed there as ``label`` (default:
    ``key``) with why and ``consequence``.
    """
    details[key] = value.rendered(render, unknown)
    if value.runtime and key not in runtime:
        runtime.append(key)
    if value.value is None and unresolved is not None:
        unresolved.append(f"{label or key} {value.explain()}{'; ' + consequence if consequence else ''}")


def _named(value: Optional[int], names: Tuple[str, ...]) -> Optional[str]:
    if value is None:
        return None
    return names[value] if 0 <= value < len(names) else f"{value:#x}"


class _Analysis:
    def __init__(self, memory: Optional[Memory], symbol_name: SymbolName, cancelled: Cancelled = None) -> None:
        self.memory = memory
        self.symbol_name = symbol_name
        self.cancelled = cancelled
        self.was_cancelled = False
        self.inventory = Inventory()
        self._memory_losses = 0
        #: How call sites were lost before pairing (each kind once); pairing then finds nothing ``unpaired``.
        self.sites_lost: Dict[str, None] = {}
        #: :meth:`_slot_name` answers per callback-object global.
        self._slots: Dict[int, Tuple[Optional[str], List[str], str]] = {}

    # helpers

    def loop(self, items: Iterable[Any]) -> "Bounded[Any]":
        """``items`` through the single bounded iteration, polling cancellation every :data:`_POLL_EVERY` steps.

        A cancel seen by the loop marks the whole analysis cancelled.
        """
        def stop(_index: int) -> None:
            self.was_cancelled = True

        def cancelled() -> bool:
            # A cancel the run-time store search saw (Memory.cancel_seen) costs no extra poll of the caller.
            return self.stopped() or (self.cancelled is not None and self.cancelled())
        # After a cancel every later loop stops at once (it never runs unpolled).
        return Bounded(items, cancelled=(lambda: True) if self.was_cancelled else cancelled,
                       poll_every=_POLL_EVERY, on_cancel=stop)

    def stopped(self) -> bool:
        """Whether a cancel was already seen (by a loop or by the run-time store search); checked per call site.

        O(1) and never calls the caller's ``cancelled``: the decoding loop checks it before
        every call site, so after a cancel at most the site in progress is finished.
        """
        if not self.was_cancelled and self.memory is not None and self.memory.cancel_seen:
            self.was_cancelled = True
        return self.was_cancelled

    def lose(self, site: CallSite, message: str) -> None:
        """Record data that a failed read or a cap dropped: a report warning, and the inventory is partial.

        Every loss of the analysis goes through here, so none is silent.
        """
        self.inventory.warnings.append(f"{site.api} at {site.address:#x}: {message}")
        self.inventory.partial = True

    def _memory_lost(self, site: Optional[CallSite]) -> List[str]:
        """Report the run-time store data :class:`Memory` dropped since the last call; returns the messages.

        ``site`` is the call site whose read caused the losses (``None`` only for the
        final flush of :func:`analyze`, which catches anything not yet reported).
        """
        if self.memory is None:
            return []
        fresh = self.memory.losses[self._memory_losses:]
        self._memory_losses = len(self.memory.losses)
        for message in fresh:
            if site is None:
                self.inventory.warnings.append(message)
                self.inventory.partial = True
            else:
                self.lose(site, message)
        return list(fresh)

    @contextlib.contextmanager
    def reading(self, site: CallSite) -> Iterator[List[str]]:
        """The single wrapper around every read of the image for ``site``.

        Whatever run-time store data :class:`Memory` drops inside the block is reported
        against ``site`` when the block ends (also when it raises), so no loss is silent
        or attributed to another site.  The yielded list receives the loss messages.
        """
        lost: List[str] = []
        self._memory_lost(None)  # anything a read outside this wrapper dropped is never charged to ``site``
        try:
            yield lost
        finally:
            lost.extend(self._memory_lost(site))

    def flush(self) -> None:
        """Report any :class:`Memory` loss not reported by :meth:`reading` (a safety net)."""
        self._memory_lost(None)

    def _decode(self, what: str, reg: Registration, call: Callable[[], Any]) -> Tuple[Any, List[Tuple[int, int]]]:
        """``call()`` (a decoder) and the image ranges it read; ``(None, [])`` with a reported loss on failure."""
        memory = self.memory
        if memory is None:
            reg.unresolved.append(f"{what} not decoded: no image bytes were supplied")
            return None, []
        with self.reading(reg.site) as lost, memory.trace() as ranges:
            decoded, failure = _attempt(call)
            if failure is not None:
                message = f"{what} not decoded: {_reason(failure)}"
                reg.unresolved.append(message)
                self.lose(reg.site, message)
        for message in lost:  # run-time store data lost while decoding: said under the registration too
            reg.notes.append(f"{what}: {message}")
        if decoded is None:
            return None, []
        if self._stores_lost(lost):
            # The single provenance verdict of a lossy decode: every value of it is marked from this key (callbacks
            # by _add_field, labels by _entry_label, texts and keys by _lost_mark), so none is shown as a fact.
            reg.details[STORES_KEY] = STORES_TEXT
            reg.notes.append(f"{what}: the run-time stores into it could not all be read, so every value shown is "
                             "read from the image (plus the stores that were read) and may be changed at run time; "
                             "its callbacks are listed as possible and its key never decides a pairing")
        for message in getattr(decoded, "losses", ()):
            self.lose(reg.site, message)
        return decoded, list(ranges)

    def _stores_lost(self, lost: List[str]) -> bool:
        """Whether run-time store data was lost during a read (``lost``) or is no longer searched (a cancel).

        The single test of :meth:`_text` and :meth:`_decode`: such a value is not a fact.
        """
        return bool(lost) or (self.memory is not None and self.memory.cancel_seen)

    @staticmethod
    def _lost_mark(reg: Registration, text: str) -> str:
        """``text`` with :data:`UNCERTAIN_TEXT` when ``reg``'s structure was decoded while stores were lost."""
        return _suffixed(text, UNCERTAIN_TEXT) if STORES_KEY in reg.details else text

    def _text(self, reader: Callable[[], str], site: CallSite, what: str,
              notes: Optional[List[str]] = None, address: Optional[int] = None) -> Optional[str]:
        """``reader()``; a failed read is ``None`` and a reported loss.  The single reader of every shown text.

        When run-time store data was lost during the read, the text may be the static
        one although code changes it at run time: it is marked so, with a note.  A text
        whose structure at ``address`` lies in writable (or not known) memory is marked
        with :data:`WRITABLE_TEXT` and a note.
        """
        memory = self.memory
        if memory is None:
            return None
        with self.reading(site) as lost, memory.trace() as ranges:
            text, failure = _attempt(reader)
            if failure is not None:
                message = f"{what} not readable: {_reason(failure)}"
                if notes is not None:
                    notes.append(message)
                self.lose(site, message)
                return None
        if self._stores_lost(lost):
            # Run-time store data was lost (or no longer searched after a cancel): the image text is not a fact.
            if notes is not None:
                notes.append(f"{what}: the run-time stores into it could not all be read, so the value shown is "
                             "read from the image and may be changed at run time")
            return _suffixed(text, UNCERTAIN_TEXT)
        return self._mark_text(text, list(ranges) + ([(address, 1)] if address else []), what, notes, site)

    def _mark_text(self, text: str, ranges: Iterable[Tuple[int, int]], what: str, notes: Optional[List[str]],
                   site: CallSite) -> str:
        """``text`` with :data:`WRITABLE_TEXT` when any byte read to produce it may change at run time.

        The single provenance mark of every shown text: ``ranges`` are ALL the image
        ranges read for it (the structure, the UNICODE_STRING, its Buffer, the
        ObjectName it points to), so a string whose Buffer lies in writable memory is
        marked even when the outer structure is read-only.
        """
        if self._text_provenance(ranges, what, notes, site):
            return _suffixed(text, WRITABLE_TEXT)
        return text

    def _detail_text(self, reg: Registration, label: str, reader: Callable[[], str], site: CallSite,
                     address: Optional[int] = None) -> Optional[str]:
        """Read the text shown under ``details[label]``; the single place every such text is read.

        ``details[label]`` first holds the raw argument (the pointer).  A text that is
        read replaces it; one that is not readable replaces it with ``"unresolved"`` (the
        reason is in the notes and the warnings), so a pointer is never left under the
        label as if it were the altitude, the component name or the GUID.
        """
        text = self._text(reader, site, label, reg.notes, address)
        reg.details[label] = "unresolved" if text is None else text
        return text

    def _writable(self, site: CallSite, ranges: Iterable[Tuple[int, int]]) -> Optional[bool]:
        """Whether any of ``ranges`` may be written at run time (False also when writability is not given).

        The single writability verdict of the analysis (see :meth:`Memory.ranges_writable`).
        """
        memory = self.memory
        if memory is None or not memory.knows_writability:
            return False
        with self.reading(site):
            return memory.ranges_writable(ranges)

    def _image_source(self, site: CallSite, value: Field, fallback: Optional[bool] = None) -> str:
        """The :attr:`CallbackRef.source` of a callback whose value is the image bytes of ``value``.

        ``static`` only when those bytes are verified read-only; :data:`WRITABLE_SOURCE` when
        they lie in writable memory or memory whose writability is not known.  ``fallback``
        is the verdict of the whole structure, used when the field's address is not known.
        """
        memory = self.memory
        if memory is None or not memory.knows_writability:
            return "static"
        state = self._writable(site, [(value.at, 1)]) if value.at else (True if fallback is None else fallback)
        return "static" if state is False else WRITABLE_SOURCE

    def _provenance(self, reg: Registration, what: str, ranges: Iterable[Tuple[int, int]]) -> Optional[bool]:
        """Say whether the image bytes decoded for ``reg`` can be overwritten at run time; the single place.

        ``ranges`` are EVERY image range the decode read (the header, its arrays, the
        strings it points to).  When any of them is in writable memory, or its memory is
        not known, ``details[MEMORY_KEY]`` and a note say so.  Each callback read from
        image bytes gets its source from :meth:`_image_source`, so no such value is shown
        as a plain image fact.  Returns the verdict (``False`` also when not given).
        """
        memory = self.memory
        if memory is None or not memory.knows_writability:
            return False
        state = self._writable(reg.site, ranges)
        reg.details[MEMORY_KEY] = _MEMORY_TEXT[state]
        if state is False:
            return False
        where = "is in writable memory" if state else "is in memory whose writability is not known"
        reg.notes.append(f"{what} (or data read through it) {where}: the values shown are its image bytes plus the "
                         "stores the analysis sees, and code it does not follow (a copy, a write through a pointer) "
                         "may change them at run time")
        return state

    def _text_provenance(self, ranges: Iterable[Tuple[int, int]], what: str, notes: Optional[List[str]],
                         site: CallSite) -> bool:
        """Whether a text read from ``ranges`` may be changed at run time (writable or unknown memory); noted."""
        memory = self.memory
        if memory is None or not memory.knows_writability:
            return False
        state = self._writable(site, ranges)
        if state is False:
            return False
        if notes is not None:
            notes.append(f"{what} is read from {'writable' if state else 'possibly writable'} memory; code the "
                         "analysis does not follow may change it at run time")
        return True

    def _entry_label(self, reg: Registration, text: str, set_at_run_time: bool, address: Optional[int],
                     ranges: Iterable[Tuple[int, int]]) -> str:
        """``text`` (a decoded value that labels callbacks: a major function, an object type, a context type, an
        operations mask) with its provenance mark.

        The single place such a label is marked (every ``detail`` given to :meth:`_add_field`
        comes from here; a test checks it): one stored at run time gets
        :data:`RUNTIME_TEXT` (unless it has it already), one read from memory that is not
        verified read-only gets :data:`WRITABLE_TEXT`; only a verified read-only image value
        is shown bare.  ``address`` is the entry's image address (else ``ranges``, the whole
        decode, decide).
        """
        if text in ("unresolved", "set at run time"):
            return text  # no value is shown, so there is nothing to mark
        if set_at_run_time or text.endswith(RUNTIME_TEXT):
            return text if text.endswith(RUNTIME_TEXT) else _suffixed(text, RUNTIME_TEXT)
        if STORES_KEY in reg.details:
            return _suffixed(text, UNCERTAIN_TEXT)
        if self._writable(reg.site, [(address, 1)] if address else ranges) is not False:
            return _suffixed(text, WRITABLE_TEXT)
        return text

    @staticmethod
    def _add_field(reg: Registration, role_name: str, value: Field, detail: str, image: str = "static",
                   uncertain: str = "") -> None:
        """Record one callback field of a decoded structure; the single place every field source is handled.

        A field that code writes at run time always yields a callback, an unresolved
        entry or both, so no run-time value is ever dropped.  ``image`` is the source of
        a callback that is the field's image bytes (``static`` only when they are verified
        read-only, see :meth:`_image_source`).  ``uncertain`` says why the entry that holds
        the field may not be registered at all (a conditional array entry); every callback
        recorded here carries it, or its own reason when the field has more than one
        possible value, so no possible callback is ever shown or named as a fact.
        """
        title = role(role_name).title
        label = f"{title} ({detail})" if detail else title
        source = value.source
        if source not in FIELD_SOURCES:  # pragma: no cover - Field validates its source
            raise ValueError(f"unhandled field source {source!r}")

        lost = STORES_DOUBT if STORES_KEY in reg.details else ""

        def add(address: int, origin: str, doubt: str = "") -> None:
            reg.callbacks.append(CallbackRef(role_name, address, detail, origin, uncertain or doubt or lost))

        replaced = "the field is also written at run time and which value is registered is not known"
        if source not in ("static", "runtime-ambiguous"):
            _Analysis._keep_image_value(reg, label, value, image, add)
        if value.value:
            add(value.value, image if source == "static" else source,
                replaced if value.static and value.static != value.value else "")
            if source == "runtime-composed":
                widths = "/".join(str(w) for w in value.widths)
                reg.notes.append(f"{label}: assembled from {widths}-byte stores made at run time")
            return
        if source in ("static", "runtime", "runtime-composed"):
            return  # a NULL callback
        if source == "runtime-ambiguous":
            listed = dict.fromkeys(c.value for c in value.candidates if c.kind == "const" and c.value)
            several = "one of several values stored into the field at run time (or the image value)"
            if value.static:
                add(value.static, image, several)
            for address in listed:
                if address != value.static:
                    add(address, source, several)
            unresolved = [c for c in value.candidates if not (c.kind == "const" and c.value)]
            null = any(c.kind == "const" and not c.value for c in value.candidates)
            reg.notes.append(f"{label} {value.explain()}; every constant value"
                             f"{' and the static one' if value.static else ''} is listed"
                             f"{' (one of them is NULL)' if null else ''}")
            for candidate in unresolved:
                if candidate.kind == "load":
                    reg.unresolved.append(f"{label} is also stored at run time from the global at "
                                          f"{candidate.value:#x}")
                else:
                    reg.unresolved.append(f"{label} is also stored at run time from an unresolved value")
            return
        reg.unresolved.append(f"{label} {value.explain()}")

    @staticmethod
    def _keep_image_value(reg: Registration, label: str, value: Field, image: str,
                          add: Callable[[int, str, str], None]) -> None:
        """List a non-zero image value that run-time stores into the field may replace.

        Whether the store runs before or after the registration (or at all: it may be
        conditional) is not known statically, so the callback in the image is never
        dropped in favour of the stored value: it is listed with its image source, marked
        uncertain, and a note says the field is also written at run time.
        """
        if not value.static or value.static == value.value:
            return
        add(value.static, image, "the image value; the field is also written at run time and which value is "
            "registered is not known")
        if value.value is not None:
            stored = "NULL" if not value.value else f"{value.value:#x}"
            written = f"is set to {stored} at run time"
        else:
            written = value.explain()
        reg.notes.append(f"{label} holds {value.static:#x} in the image and {written}; whether that store runs "
                         "before the registration is not known, so the image value is listed too")

    def doubt(self, reg: Registration, messages: Iterable[str]) -> None:
        """Record values that may or may not apply (both are followed): unresolved entries and report warnings.

        The single place an uncertain control value (an array count, pointer or terminator,
        a callout key set at run time to another value than the image's) reaches the
        report, so it is never only a note.  Nothing was dropped, so the inventory is not
        marked partial.
        """
        for message in messages:
            reg.unresolved.append(message)
            self.inventory.warnings.append(f"{reg.site.api} at {reg.site.address:#x}: {message}")

    def _struct_pointer(self, reg: Registration, arg: ArgValue, struct: str) -> Optional[int]:
        if arg.kind == "const" and arg.value:
            return arg.value
        if arg.kind == "stack":
            reg.unresolved.append(f"{struct} is built on the stack at run time; stack-built structures are not "
                                  "decoded")
        elif arg.kind == "load":
            reg.unresolved.append(f"{struct} pointer is loaded from the global at {arg.value:#x}; not decoded")
        else:
            reg.unresolved.append(f"{struct} pointer is not resolved")
        return None

    @staticmethod
    def _slot_identity(reg: Registration, arg: ArgValue, what: str) -> None:
        if arg.kind == "const" and arg.value:
            reg.identities.append(("load", arg.value))
            reg.details[what] = f"{arg.value:#x}"
        elif arg.kind == "stack":
            reg.notes.append(f"the {what} is written to a stack variable; it cannot be matched with an "
                             "unregistration")

    # registrations

    def register(self, site: CallSite, spec: ApiSpec, objects: Dict[int, List[Dict[str, Any]]]) -> None:
        reg = Registration(site=site, kind=spec.kind, group=spec.group)
        for label, index in spec.extra:
            arg = site.arg(index)
            if label in _TEXT_LABELS:
                # The text is read through the pointer by ``_extras``; never show the pointer as the text.
                reg.details[label] = "unresolved"
                if not (arg.kind == "const" and arg.value and self.memory is not None):
                    reg.notes.append(f"{label}: the argument is {arg.describe()}; the text it points to is not read")
                continue
            if arg.kind != "unknown":
                reg.details[label] = arg.describe()
        if spec.remove_arg is not None:
            flag = site.arg(spec.remove_arg)
            if flag.kind == "const" and flag.value:
                self._removal(site, spec)
                return
            if flag.kind != "const":
                reg.remove_flag_resolved = False
                reg.notes.append("the Remove flag is not a constant; this call registers or removes the routine "
                                 "depending on its caller")
        if spec.callback_arg is not None and spec.role is not None:
            arg = site.arg(spec.callback_arg)
            if arg.kind == "const" and arg.value:
                # With a Remove flag that is not a constant the call may remove the routine: it is only possible.
                reg.callbacks.append(CallbackRef(spec.role, arg.value,
                                                 uncertain="" if reg.remove_flag_resolved else REMOVE_DOUBT))
            else:
                reg.unresolved.append(f"the {role(spec.role).title} argument is {arg.describe()}")
            if spec.group in ROUTINE_GROUPS:
                identity = value_identity(arg)
                if identity is not None:
                    reg.identities.append(identity)
        if spec.record_arg is not None:
            record = site.arg(spec.record_arg)
            identity = value_identity(record)
            if identity is not None:
                reg.identities.append(identity)
                reg.details["CallbackRecord"] = record.describe()
        if spec.handle_arg is not None:
            self._slot_identity(reg, site.arg(spec.handle_arg), "handle slot")
        if spec.handle_from_result:
            if site.result_slot:
                reg.identities.append(("load", site.result_slot))
                reg.details["handle slot"] = f"{site.result_slot:#x}"
            else:
                reg.notes.append("the returned registration handle is not stored to a global right after the "
                                 "call; it cannot be matched with an unregistration")
        self._extras(reg, spec, site, objects)
        if spec.struct_kind == "ob":
            self._ob(reg, site.arg(spec.struct_arg))
        elif spec.struct_kind == "flt":
            self._flt(reg, site.arg(spec.struct_arg))
        elif spec.struct_kind == "wfp":
            self._wfp(reg, site.arg(spec.struct_arg), spec.wfp_version or 0)
        self.inventory.registrations.append(reg)

    def _removal(self, site: CallSite, spec: ApiSpec) -> None:
        arg = site.arg(spec.callback_arg)
        identity = value_identity(arg)
        notes = [] if identity else [f"the routine argument is {arg.describe()}"]
        self.inventory.unregistrations.append(Unregistration(site, spec.group, identity, notes))

    def _extras(self, reg: Registration, spec: ApiSpec, site: CallSite, objects: Dict[int, List[Dict[str, Any]]]) -> None:
        memory = self.memory
        if spec.name == "CmRegisterCallbackEx":
            altitude = site.arg(1)
            if altitude.kind == "const" and altitude.value and memory is not None:
                runtime: List[str] = []
                text = self._detail_text(reg, "Altitude", lambda: read_unicode_string(
                    memory, altitude.value, "Altitude", runtime, required=True), site, altitude.value)
                if text is not None and runtime:
                    note, replaced = runtime_text_note(memory, "Altitude", runtime, lambda: read_unicode_string(
                        memory, altitude.value, "Altitude", required=True), text)
                    reg.notes.append(note)
                    if replaced:  # the image holds another altitude: the shown one is not a plain fact
                        # _suffixed never adds a second mark to a text that already carries one (an uncertain read).
                        reg.details["Altitude"] = _suffixed(text, RUNTIME_TEXT)
                if text == "":
                    reg.notes.append(empty_altitude_note(spec.name))
        elif spec.name.startswith("KeRegisterBugCheck"):
            component = site.arg(4 if spec.name == "KeRegisterBugCheckCallback" else 3)
            if component.kind == "const" and component.value and memory is not None:
                self._detail_text(reg, "Component", lambda: read_ascii_z(memory, component.value, "Component"), site,
                                  component.value)
            if spec.name == "KeRegisterBugCheckReasonCallback":
                reason = site.arg(2)
                if reason.kind == "const":
                    reg.details["Reason"] = _named(reason.value, _BUGCHECK_REASONS)
        elif spec.name == "PoRegisterPowerSettingCallback":
            guid = site.arg(1)
            if guid.kind == "const" and guid.value and memory is not None:
                self._detail_text(reg, "SettingGuid", lambda: read_guid(memory, guid.value, "SettingGuid"), site,
                                  guid.value)
        elif spec.name == "PsSetCreateThreadNotifyRoutineEx":
            kind = site.arg(0)
            if kind.kind == "const":
                reg.details["NotifyType"] = _named(kind.value, _THREAD_NOTIFY_TYPES)
        elif spec.name == "PsSetCreateProcessNotifyRoutineEx2":
            kind = site.arg(0)
            if kind.kind == "const":
                reg.details["NotifyType"] = _named(kind.value, _PROCESS_NOTIFY_TYPES)
        elif spec.name == "ExRegisterCallback":
            source = site.arg(0)
            records = objects.get(source.value) if source.kind == "load" else None
            if records:
                self._callback_object(reg, source, records)
            elif source.kind != "unknown":
                reg.details["CallbackObject"] = f"{source.describe()} (name not resolved)"

    def _callback_object(self, reg: Registration, source: ArgValue, records: List[Dict[str, Any]]) -> None:
        """Show the callback object an ExRegisterCallback loads from a global; the single place it is named.

        ``records`` are EVERY ExCreateCallback site that stores into that global.  A name is
        shown only when they all give the same one; otherwise which object the global holds
        when the call runs is not known (the stores are not ordered by dominance), so the
        name is not resolved and a doubt lists the names (none is dropped or shown as a fact).
        The verdict is computed once per global (:meth:`_slot_name`), so many registrations
        that load one global stay linear.
        """
        name, notes, doubt = self._slot_name(source.value, records)
        reg.details["CallbackObject"] = name if name is not None else f"{source.describe()} (name not resolved)"
        reg.notes.extend(notes)
        if doubt:
            self.doubt(reg, [doubt])

    def _slot_name(self, slot: int, records: List[Dict[str, Any]]) -> Tuple[Optional[str], List[str], str]:
        """``(name shown or None, notes, doubt)`` for the global ``slot``; memoized per global."""
        found = self._slots.get(slot)
        if found is not None:
            return found
        names = list(dict.fromkeys(record.get("name") for record in records))
        if len(names) == 1 and names[0]:
            guessed = any(record.get("guessed") for record in records)
            notes = [note for record in records[:_NAMES_LISTED] for note in record.get("notes") or ()]
            found = (names[0] + (" (guessed)" if guessed else ""), notes, "")
        elif len(names) == 1:
            found = (None, [], "")
        else:
            shown = ", ".join(f"{name!r}" if name else "a name that is not resolved" for name in names[:_NAMES_LISTED])
            more = f" and {len(names) - _NAMES_LISTED} more" if len(names) > _NAMES_LISTED else ""
            found = (None, [], f"CallbackObject: {len(records)} ExCreateCallback sites store a callback object into "
                               f"the global at {slot:#x}, named {shown}{more}; which one it holds when this call "
                               "runs is not known")
        self._slots[slot] = found
        return found

    def _ob(self, reg: Registration, arg: ArgValue) -> None:
        address = self._struct_pointer(reg, arg, "OB_CALLBACK_REGISTRATION")
        if address is None:
            return
        memory = self.memory
        decoded, ranges = self._decode("OB_CALLBACK_REGISTRATION", reg,
                                       lambda: decode_ob_registration(memory, address, self.symbol_name))
        if decoded is None:
            return
        state = self._provenance(reg, "the OB_CALLBACK_REGISTRATION", ranges)
        runtime = list(decoded.runtime)
        _show(reg.details, "Version", decoded.version_field, lambda v: f"{v:#06x}", runtime, reg.unresolved)
        if decoded.altitude is None:
            reg.details["Altitude"] = "unresolved"
        else:
            text = _suffixed(decoded.altitude, RUNTIME_TEXT) if decoded.altitude_runtime else decoded.altitude
            reg.details["Altitude"] = self._mark_text(self._lost_mark(reg, text), decoded.altitude_ranges, "Altitude",
                                                      reg.notes, reg.site)
        _show(reg.details, "OperationRegistrationCount", decoded.count_field, int, runtime, reg.unresolved,
              "the operation array is not decoded, so its callbacks are unknown")
        _show(reg.details, "RegistrationContext", decoded.context, _hex, runtime, reg.unresolved,
              label="RegistrationContext", unknown=UNRESOLVED)
        _mark_runtime(reg.details, runtime)
        operations = []
        for op in decoded.operations:
            names = operation_names(op.operations.value) if op.operations.value is not None else [UNRESOLVED]
            object_type = op.object_type or ("set at run time" if op.object_type_field.runtime else UNRESOLVED)
            if op.object_type is None and op.object_type_field.runtime:
                # An object type set at run time to a value that is not named is listed like every unresolved field.
                reg.unresolved.append(f"ObjectType of operation entry {op.index} "
                                      f"{op.object_type_field.explain() or 'is set at run time to NULL'}; the object "
                                      "type its callbacks apply to is not known")
            # The entry marks a run-time ObjectType under SetAtRunTime.  The callbacks it labels carry a mark in their
            # detail whenever the label is not the one possible type: a run-time type over another type in the image
            # (with NULL in the image the registration cannot succeed under the image value, so the run-time type is
            # the one the callbacks get), or an image type in memory that is not verified read-only.
            if op.object_type_field.runtime:
                label = object_type if op.object_type_image is None else \
                    self._entry_label(reg, object_type, True, op.address, ranges)
            else:
                label = self._entry_label(reg, object_type, False, op.address, ranges)
            # The operations mask labels the callbacks too: one stored at run time is marked.  Its memory is stated by
            # the object type's mark and ImageMemory already, so no range is given for it here.
            mask = self._entry_label(reg, ", ".join(names), bool(op.operations.runtime and op.operations.value is not None),
                                     None, ())
            detail = f"{label}: {mask}"
            entry: Dict[str, Any] = {"ObjectType": object_type}
            entry_runtime = list(op.runtime)
            _show(entry, "Operations", op.operations, lambda _v, names=names: names, entry_runtime, reg.unresolved,
                  label=f"Operations of operation entry {op.index}", unknown=[UNRESOLVED])
            if op.object_type_image is not None:
                entry["ObjectTypeInImage"] = op.object_type_image
            _show(entry, "PreOperation", op.pre, _hex, entry_runtime)
            _show(entry, "PostOperation", op.post, _hex, entry_runtime)
            operations.append(_conditional(_mark_runtime(entry, entry_runtime), op.conditional))
            self._add_field(reg, "ob_pre", op.pre, detail, self._image_source(reg.site, op.pre, state), op.conditional)
            self._add_field(reg, "ob_post", op.post, detail, self._image_source(reg.site, op.post, state),
                            op.conditional)
        reg.details["Operations"] = operations
        reg.notes.extend(decoded.notes)
        self.doubt(reg, decoded.uncertain)

    def _flt(self, reg: Registration, arg: ArgValue) -> None:
        address = self._struct_pointer(reg, arg, "FLT_REGISTRATION")
        if address is None:
            return
        memory = self.memory
        decoded, ranges = self._decode("FLT_REGISTRATION", reg, lambda: decode_flt_registration(memory, address))
        if decoded is None:
            return
        state = self._provenance(reg, "the FLT_REGISTRATION", ranges)
        runtime = list(decoded.runtime)
        _show(reg.details, "Size", decoded.size_value, int, runtime, reg.unresolved, "it is not checked")
        _show(reg.details, "Version", decoded.version_field, lambda v: f"{v:#06x}", runtime, reg.unresolved,
              f"the structure is decoded with the {decoded.version:#06x} layout")
        _show(reg.details, "Flags", decoded.flags_field, lambda _v: decoded.flag_names or ["0"], runtime,
              reg.unresolved, unknown=[UNRESOLVED])
        _mark_runtime(reg.details, runtime)
        for role_name, value in decoded.callbacks.items():
            self._add_field(reg, role_name, value, "", self._image_source(reg.site, value, state),
                            decoded.callback_conditions.get(role_name, ""))
        operations = []
        for op in decoded.operations:
            entry: Dict[str, Any] = {"MajorFunction": op.major_name}
            entry_runtime = list(op.runtime)
            _show(entry, "Flags", op.flags_field, lambda _v, op=op: op.flag_names or ["0"], entry_runtime,
                  reg.unresolved, label=f"Flags of operation entry {op.index}", unknown=[UNRESOLVED])
            _show(entry, "PreOperation", op.pre, _hex, entry_runtime)
            _show(entry, "PostOperation", op.post, _hex, entry_runtime)
            operations.append(_conditional(_mark_runtime(entry, entry_runtime), op.conditional))
            # A MajorFunction that is not a verified read-only image fact (stored at run time, or read from memory
            # that may be written) never names the callback as if it were.
            detail = self._entry_label(reg, op.major_name, "MajorFunction" in op.runtime, op.address, ranges)
            self._add_field(reg, "flt_pre", op.pre, detail, self._image_source(reg.site, op.pre, state), op.conditional)
            self._add_field(reg, "flt_post", op.post, detail, self._image_source(reg.site, op.post, state),
                            op.conditional)
        reg.details["Operations"] = operations
        contexts = []
        for ctx in decoded.contexts:
            entry = {"ContextType": ctx.type_name}
            entry_runtime = list(ctx.runtime)
            _show(entry, "Size", ctx.size_field, lambda _v, ctx=ctx: "variable" if ctx.size is None else ctx.size,
                  entry_runtime, reg.unresolved, label=f"Size of context entry {ctx.index}", unknown=UNRESOLVED)
            _show(entry, "PoolTag", ctx.pool_tag_field, lambda _v, ctx=ctx: ctx.pool_tag, entry_runtime,
                  reg.unresolved, label=f"PoolTag of context entry {ctx.index}", unknown=UNRESOLVED)
            contexts.append(_conditional(_mark_runtime(entry, entry_runtime), ctx.conditional))
            # A ContextType that is not a verified read-only image fact never labels the callbacks as if it were.
            label = self._entry_label(reg, ctx.type_name, "ContextType" in ctx.runtime, ctx.address, ranges)
            for role_name, value in (("flt_context_cleanup", ctx.cleanup), ("flt_context_allocate", ctx.allocate),
                                     ("flt_context_free", ctx.free)):
                self._add_field(reg, role_name, value, label, self._image_source(reg.site, value, state),
                                ctx.conditional)
        reg.details["Contexts"] = contexts
        reg.notes.extend(decoded.notes)
        self.doubt(reg, decoded.uncertain)

    def _wfp(self, reg: Registration, arg: ArgValue, version: int) -> None:
        address = self._struct_pointer(reg, arg, f"FWPS_CALLOUT{version}")
        if address is None:
            return
        memory = self.memory
        decoded, ranges = self._decode(f"FWPS_CALLOUT{version}", reg,
                                       lambda: decode_wfp_callout(memory, address, version))
        if decoded is None:
            return
        state = self._provenance(reg, f"the FWPS_CALLOUT{version}", ranges)
        if decoded.key and "calloutKey" not in decoded.runtime:
            # The image key: marked when its bytes may change at run time (the identity stays the key itself), or
            # when the run-time stores into it could not all be read (then it never decides a pairing).
            reg.details["calloutKey"] = self._mark_text(self._lost_mark(reg, decoded.key), [(address, 16)],
                                                        "calloutKey", reg.notes, reg.site)
        else:
            reg.details["calloutKey"] = self._lost_mark(reg, decoded.key) if decoded.key else UNRESOLVED
        runtime = list(decoded.runtime)
        _show(reg.details, "flags", decoded.flags_field, lambda _v: decoded.flag_names or ["0"], runtime,
              reg.unresolved, unknown=[UNRESOLVED])
        _mark_runtime(reg.details, runtime)
        keys = [key for key in (decoded.key, decoded.image_key if decoded.key else None) if key]
        for key in keys:
            # The same rule as an unregistration's key (_key_identity): a key read while stores were lost is uncertain.
            identity, why = _key_identity(self._lost_mark(reg, key))
            reg.identities.append(identity)
            if why:
                reg.uncertain_identities.append(identity)
                reg.notes.append(f"calloutKey {key}: {why}; it never makes this registration paired or UNPAIRED")
        if len(keys) == 2:
            # Which key the callout is registered with is not known: both pair, neither alone confirms a pairing.
            reg.identity_alternatives = [("guid", decoded.key), ("guid", decoded.image_key)]
        for role_name, value in ((f"wfp_classify{version}", decoded.classify), (f"wfp_notify{version}", decoded.notify),
                                 ("wfp_flow_delete", decoded.flow_delete)):
            self._add_field(reg, role_name, value, "", self._image_source(reg.site, value, state))
        reg.notes.extend(decoded.notes)
        self.doubt(reg, decoded.uncertain)

    # unregistrations and helpers

    def unregister(self, site: CallSite, spec: ApiSpec) -> None:
        arg = site.arg(0)
        identity: Optional[Tuple[str, Any]] = None
        uncertain = ""
        notes: List[str] = []
        if spec.identity in ("routine", "record"):
            identity = value_identity(arg)
        elif spec.identity == "slot":
            if arg.kind == "load" and arg.value:
                identity = ("load", arg.value)
        elif spec.identity == "guid" and arg.kind == "const" and arg.value and self.memory is not None:
            memory = self.memory
            text = self._text(lambda: read_guid(memory, arg.value, "calloutKey"), site, "calloutKey", notes, arg.value)
            if text is not None:
                identity, uncertain = _key_identity(text)
        if identity is None:
            notes.append(f"the argument is {arg.describe()}; it is not matched by identity")
        self.inventory.unregistrations.append(Unregistration(site, spec.group, identity, notes, uncertain=uncertain))

    def callback_objects(self, creates: List[CallSite], strings: List[CallSite]) -> Dict[int, List[Dict[str, Any]]]:
        """ExCreateCallback sites keyed by the global that receives the callback object (every site per global).

        Linear in the number of sites: the strings are grouped by function once and
        each function's ``\\Callback\\`` names are read once.  Every loop polls cancellation.
        """
        found: Dict[int, List[Dict[str, Any]]] = {}
        by_function: Dict[int, List[int]] = {}
        for string in self.loop(strings):
            source = string.arg(1)
            if string.function_start is not None and source.kind == "const" and source.value:
                by_function.setdefault(string.function_start, []).append(source.value)
        guesses: Dict[int, Optional[str]] = {}
        for site in self.loop(creates):
            slot = site.arg(0)
            record: Dict[str, Any] = {"site": site.address, "function": site.function, "slot": None, "name": None,
                                      "guessed": False, "notes": []}
            if slot.kind == "const" and slot.value:
                record["slot"] = slot.value
            attributes = site.arg(1)
            memory = self.memory
            if attributes.kind == "const" and attributes.value and memory is not None:
                record["name"] = self._object_name(memory, attributes.value, site, record["notes"])
            if record["name"] is None and memory is not None and site.function_start is not None:
                if site.function_start not in guesses:
                    guesses[site.function_start] = self._guess(by_function.get(site.function_start, []), site)
                guess = guesses[site.function_start]
                if guess is not None:
                    record["name"] = guess
                    record["guessed"] = True
            self.inventory.callback_objects.append(record)
            if record["slot"] is not None:
                # Every site that stores into the global is kept: a later one never replaces an earlier one.
                found.setdefault(record["slot"], []).append(record)
        return found

    def _object_name(self, memory: Memory, address: int, site: CallSite, notes: List[str]) -> Optional[str]:
        """The callback object name of the OBJECT_ATTRIBUTES at ``address``, marked like every shown text.

        A name whose OBJECT_ATTRIBUTES, ObjectName or UNICODE_STRING fields code sets at run
        time is shown with :data:`RUNTIME_TEXT` and a note that names the image value, never
        as a plain fact.
        """
        runtime: List[str] = []
        what = "the callback object name"
        text = self._text(lambda: read_object_attributes_name(memory, address, runtime=runtime), site, what, notes,
                          address)
        if text is not None and runtime:
            note, replaced = runtime_text_note(memory, "The callback object name", runtime,
                                               lambda: read_object_attributes_name(memory, address), text)
            notes.append(note)
            if replaced:  # the image holds another name: the shown one is not a plain fact
                return _suffixed(text, RUNTIME_TEXT)
        return text

    def _guess(self, addresses: List[int], site: CallSite) -> Optional[str]:
        """The single ``\\Callback\\...`` string among ``addresses``, if exactly one (marked like any shown text).

        The guess is decoration, so an unreadable string is a note, not a loss; but a
        read budget used up here is a loss like anywhere else.  The loop polls
        cancellation.
        """
        memory = self.memory
        names: Dict[str, List[Tuple[int, int]]] = {}
        unreadable = 0
        for address in self.loop(dict.fromkeys(addresses)):
            with self.reading(site), memory.trace() as ranges:  # type: ignore[union-attr]
                text, failure = _attempt(lambda: read_utf16_z(memory, address))  # type: ignore[arg-type]
            if isinstance(failure, LimitError) or (failure is not None and not isinstance(failure, ParseError)):
                # A used-up budget or a defect is a loss like anywhere else (an unreadable string is a note below).
                self.lose(site, f"the callback object name was not guessed: {_reason(failure)}")
                return None
            if failure is not None:
                unreadable += 1
                continue
            if text.lower().startswith(CALLBACK_DIRECTORY):
                names.setdefault(text, []).extend(ranges)
        if unreadable:
            # An unreadable string may be another ``\Callback\`` name, so even a single guess is uncertain: said so.
            outcome = ("the single readable name is still shown as the guess, but it may be wrong" if len(names) == 1
                       else "no name was guessed")
            self.inventory.warnings.append(
                f"{site.api} at {site.address:#x}: {unreadable} string{'s' if unreadable != 1 else ''} of the "
                f"function could not be read while guessing the callback object name; {outcome}")
        if len(names) != 1:
            return None
        ((name, ranges_read),) = names.items()
        return self._mark_text(name, ranges_read, "the guessed callback object name", None, site)

    def site(self, site: CallSite, spec: ApiSpec, objects: Dict[int, List[Dict[str, Any]]]) -> None:
        """Analyse one call site through the single guard: a failure skips that site with a reported loss."""
        if spec.action == "register":
            _done, failure = _attempt(lambda: self.register(site, spec, objects))
        elif spec.action == "unregister":
            _done, failure = _attempt(lambda: self.unregister(site, spec))
        else:
            return
        if failure is not None:
            self.lose(site, f"the call site was not analysed ({_reason(failure)}); it is skipped")
            self.sites_lost["a call site that could not be analysed was skipped"] = None


def _hex(value: Optional[int]) -> Optional[str]:
    return f"{value:#x}" if value else None


#: Every provenance mark a shown text may end with.
_MARKS = (UNCERTAIN_TEXT, WRITABLE_TEXT, RUNTIME_TEXT)


def _suffixed(text: str, mark: str) -> str:
    """``text`` followed by ``mark``; the single way a shown text gets a provenance mark (an empty text is ``""``).

    A text that already carries a mark keeps it and gets no second one.
    """
    if any(text.endswith(f" {known}") for known in _MARKS):
        return text
    return f"{text if text else chr(34) * 2} {mark}"


def _identity_text(text: str) -> Tuple[str, str]:
    """``(the text without its provenance mark, why it is uncertain)``; the single way a shown text becomes an identity.

    A mark is never part of an identity (it would never match the other side).  A text
    read from writable memory is still the key the image holds (the note says so); one
    read while run-time store data was lost may be another key at run time, so it is
    uncertain and pairing never decides a registration with it alone.
    """
    for mark in _MARKS:
        if text.endswith(f" {mark}"):
            bare = text[:-len(mark) - 1]
            if mark == WRITABLE_TEXT:
                return bare, ""
            return bare, (f"the key was read from the image while the run-time stores into it could not all be "
                          f"read ({mark}); code may set another key at run time")
    return text, ""


def _key_identity(text: str) -> Tuple[Tuple[str, Any], str]:
    """``(("guid", key), why it is uncertain)`` of a shown callout key; the single rule of both sides of a pair.

    A registration's key and an unregistration's key become identities here alike, so a key
    read while the run-time stores into it could not all be read is uncertain on either
    side and never decides a pairing alone.
    """
    key, why = _identity_text(text)
    return ("guid", key), why


def _conditional(entry: Dict[str, Any], why: str) -> Dict[str, Any]:
    """Add :data:`CONDITIONAL_KEY` to a decoded array entry that may not be part of the registration."""
    if why:
        entry[CONDITIONAL_KEY] = why
    return entry


def analyze(sites: Iterable[CallSite], memory: Optional[Memory] = None, symbol_name: SymbolName = None,
            cancelled: Cancelled = None, sites_lost: Optional[str] = None) -> Inventory:
    """Build the :class:`Inventory` of ``sites``.

    ``memory`` gives access to the image for structure decoding (without it,
    structures are reported as not decoded).  ``symbol_name(address)`` names
    imported object types.  A cancel or the :data:`MAX_SITES` cap stops early;
    the inventory is then marked partial and its warnings say so.  A record that is
    not a :class:`CallSite` is skipped with a warning; an input with no CallSite record
    at all is an argument error (``TypeError``).

    ``sites_lost`` says how call sites may be missing from ``sites`` (the caller's search
    for them lost data: a failed read, a cap, a cancel).  Then, as after a site this
    analysis skips or a cap it hits, no registration is ``unpaired``: an unregistration
    that undoes it may be among the lost sites, so it is ``undetermined`` with the reason.
    """
    analysis = _Analysis(memory, symbol_name, cancelled)
    inventory = analysis.inventory
    if sites_lost:
        analysis.sites_lost[sites_lost] = None
        inventory.partial = True
    accepted: List[Tuple[CallSite, ApiSpec]] = []
    total = unknown = invalid = 0
    # O(1) per site and no image reads, through the single bounded, polled loop: at most MAX_INPUT_SITES sites
    # are looked at (more is an "at least N" warning) and cancellation is polled every _POLL_EVERY sites from site
    # _POLL_EVERY on (the decoding loop polls at its first site, so a short input is polled there).
    polls = itertools.count()
    first = Bounded(sites, cap=MAX_INPUT_SITES, poll_every=_POLL_EVERY,
                    cancelled=None if cancelled is None else (lambda: next(polls) > 0 and cancelled()),
                    on_cancel=lambda _count: setattr(analysis, "was_cancelled", True))
    for site in first:
        if not isinstance(site, CallSite):
            # One record that is not a CallSite is skipped with a warning; it never aborts the analysis.
            invalid += 1
            if invalid <= _UNKNOWN_LISTED:
                inventory.warnings.append(f"record {first.count} is a {type(site).__name__}, not a CallSite; it is "
                                          "skipped")
            inventory.partial = True
            analysis.sites_lost["records that are not call sites were skipped"] = None
            continue
        spec = spec_for(site.api)  # a dictionary lookup of the validated CallSite.api
        if spec is None:
            unknown += 1
            if unknown <= _UNKNOWN_LISTED:
                inventory.warnings.append(f"{site.api} at {site.address:#x} is not a known API; ignored")
            continue
        total += 1
        if len(accepted) < MAX_SITES:
            accepted.append((site, spec))
    if invalid and invalid == first.count:
        # Not one CallSite record: the caller passed the wrong kind of input (an argument error, never a partial run).
        raise TypeError("analyze() needs CallSite records")
    if invalid > _UNKNOWN_LISTED:
        inventory.warnings.append(f"{invalid} records that are not CallSite records were skipped (the first "
                                  f"{_UNKNOWN_LISTED} are listed)")
    if unknown > _UNKNOWN_LISTED:
        inventory.warnings.append(f"{unknown} call sites of unknown APIs were ignored (the first {_UNKNOWN_LISTED} "
                                  "are listed)")
    if first.capped:
        inventory.partial = True
        analysis.sites_lost[f"only the first {MAX_INPUT_SITES} call sites were looked at"] = None
        inventory.warnings.append(f"{at_least(MAX_INPUT_SITES + 1, 'call sites')} were passed; only the first "
                                  f"{MAX_INPUT_SITES} were looked at")
    if total > MAX_SITES:
        inventory.partial = True
        analysis.sites_lost[f"only the first {MAX_SITES} call sites were analysed"] = None
        inventory.warnings.append(f"{at_least(total, 'call sites')} were found; only the first {MAX_SITES} were "
                                  "analysed")
    creates = [site for site, spec in accepted if spec.kind == "callback_object"]
    strings = [site for site, spec in accepted if spec.kind == "unicode_string"]
    if memory is not None:
        # RtlInitUnicodeString(DestinationString, SourceString) fills a UNICODE_STRING by a call, not a store:
        # the decoders read such a string from its source, never from the zero bytes in the image.
        _set, failure = _attempt(lambda: memory.set_string_inits(
            (string.arg(0).value, string.arg(1)) for string in analysis.loop(strings)
            if string.arg(0).kind == "const" and string.arg(0).value))
        if failure is not None:
            inventory.partial = True
            inventory.warnings.append(f"the RtlInitUnicodeString calls were not read ({_reason(failure)}); a string "
                                      "they fill may be shown as not resolved")
    objects: Dict[int, List[Dict[str, Any]]] = {}
    if not analysis.was_cancelled:
        found, failure = _attempt(lambda: analysis.callback_objects(creates, strings))
        if failure is not None:
            inventory.partial = True
            inventory.warnings.append(f"the callback objects were not read ({_reason(failure)}); their names are "
                                      "not resolved")
        objects = found or {}
    done = 0
    stage = "decoding"
    if not analysis.was_cancelled:
        for site, spec in analysis.loop(accepted):
            if analysis.stopped():  # a cancel the store search saw: no further site is decoded (O(1), no poll)
                break
            done += 1
            analysis.site(site, spec, objects)
    if not analysis.stopped():
        stage = "pairing"
        failed: List[str] = []
        missing = "; ".join(analysis.sites_lost) or None
        paired, failure = _attempt(lambda: pair(inventory.registrations, inventory.unregistrations, cancelled,
                                                failed, missing))
        if failed:  # a registration whose pairing failed is undetermined; the others are paired
            inventory.partial = True
            inventory.warnings.extend(failed)
        if failure is not None:
            inventory.partial = True
            inventory.warnings.append(f"pairing failed ({_reason(failure)}); registrations not reached stay "
                                      "undetermined")
        elif not paired:
            analysis.was_cancelled = True
    analysis.flush()
    if analysis.was_cancelled:
        inventory.partial = True
        if stage == "pairing":
            inventory.warnings.append(f"the analysis was cancelled after {done} of {len(accepted)} call sites were "
                                      "decoded, while pairing them; the pairing is incomplete and the inventory is "
                                      "partial")
        else:
            inventory.warnings.append(f"the analysis was cancelled after {done} of {len(accepted)} call sites; "
                                      "the inventory is partial")
    return inventory
