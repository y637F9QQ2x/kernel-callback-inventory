"""Records exchanged between the adapter, the decoders, pairing and the report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

#: How a decoded value that code sets at run time from a value the analysis does not resolve is shown.
UNRESOLVED_RUNTIME = "set at run time (unresolved)"

__all__ = [
    "UNRESOLVED_RUNTIME",
    "fit",
    "ARG_KINDS",
    "ArgValue",
    "CallSite",
    "CallbackRef",
    "SINGLE_VALUE_SOURCES",
    "CONFIRMED_SOURCES",
    "is_confirmed",
    "is_fact",
    "FIELD_SOURCES",
    "Field",
    "Inventory",
    "MATCH_STATES",
    "match_state",
    "Registration",
    "Unregistration",
    "UNKNOWN",
]

#: How an argument (or a value stored into a structure field) was resolved.
#: ``const``: a constant (an address or a number); ``load``: the value loaded from the
#: constant address ``value`` (a global); ``stack``: the address of a stack variable
#: (a structure or handle built on the stack); ``unknown``: anything else.
ARG_KINDS = ("const", "load", "stack", "unknown")


@dataclass(frozen=True, slots=True)
class ArgValue:
    kind: str = "unknown"
    value: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ARG_KINDS:
            raise ValueError(f"unknown argument kind {self.kind!r}")
        if not isinstance(self.value, int) or isinstance(self.value, bool):
            raise TypeError("ArgValue.value must be an int")

    @property
    def const(self) -> Optional[int]:
        return self.value if self.kind == "const" else None

    def describe(self) -> str:
        if self.kind == "const":
            return f"{self.value:#x}"
        if self.kind == "load":
            return f"[{self.value:#x}]"
        if self.kind == "stack":
            return "stack"
        return "unresolved"


UNKNOWN = ArgValue("unknown", 0)


def fit(value: int, width: int) -> int:
    """``value`` as a ``width``-byte store leaves it in memory (the low bytes, never negative).

    The single place a constant meets the width of the store or field that holds it: a
    constant wider than its store (``low.d(address)``, an addition that overflows) is
    what the CPU truncates it to, never a value no such field can hold.
    """
    return value & ((1 << (8 * width)) - 1) if width > 0 else 0


#: Every :attr:`Field.source`.  Consumers handle each one (see :func:`field_values`).
FIELD_SOURCES = ("static", "runtime", "runtime-composed", "runtime-load", "runtime-unknown", "runtime-ambiguous",
                 "runtime-partial")


@dataclass(frozen=True, slots=True)
class Field:
    """One decoded pointer-sized or integer structure field.

    ``value`` is the one value the field is known to hold, else ``None``.  ``source`` is

    * ``static``: the bytes in the image;
    * ``runtime``: code stores one constant into the field;
    * ``runtime-composed``: code stores constants into parts of the field (narrower
      stores); ``value`` is the assembled value;
    * ``runtime-load``: code stores a value loaded from the global ``load_from``;
    * ``runtime-unknown``: code stores a value that is not resolved;
    * ``runtime-ambiguous``: code stores more than one different value; ``candidates``
      holds them (``value`` is ``None``, ``static`` keeps the image bytes);
    * ``runtime-partial``: code stores into the field with a width that does not match
      it and the result cannot be assembled; ``candidates`` holds the stored values.
    """

    value: Optional[int]
    source: str = "static"
    load_from: Optional[int] = None
    #: The value of the image bytes, when run-time stores make it differ from ``value``.
    static: Optional[int] = None
    #: The distinct values stored at run time (``runtime-ambiguous`` / ``runtime-partial``).
    candidates: Tuple[ArgValue, ...] = ()
    #: Widths of run-time stores into the field (``runtime-composed`` / ``runtime-partial``).
    widths: Tuple[int, ...] = ()
    #: The image address the field was read from (``None`` when not known); the provenance checks use it.
    at: Optional[int] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.source not in FIELD_SOURCES:
            raise ValueError(f"unknown field source {self.source!r}")

    @property
    def runtime(self) -> bool:
        return self.source.startswith("runtime")

    @property
    def resolved(self) -> bool:
        """Whether ``value`` is the one value the field holds."""
        return self.value is not None

    def possible(self) -> Optional[Tuple[int, ...]]:
        """Every value the field may hold when the structure is used, the run-time one first; ``None``: unresolved.

        The single answer to "which value does the kernel see" for a field that controls
        what else is decoded (an array count, an array pointer, a terminator, a key).  A
        resolved run-time value that differs from the image bytes gives both values: the
        store may be conditional or run after the registration (it does not dominate it
        in any way the analysis can prove), so the image value is never dropped.  A static
        field, or a store of the image value itself, gives one value.
        """
        if self.value is None:
            return None
        if self.runtime and self.static is not None and self.static != self.value:
            return (self.value, self.static)
        return (self.value,)

    def rendered(self, render: Callable[[int], Any], unknown: Any = UNRESOLVED_RUNTIME) -> Any:
        """The single way a decoded scalar is shown: ``render(value)``, or ``unknown`` when not resolved.

        A field whose run-time value is not resolved is never shown with its image value
        (or a fallback) as if it were the fact.
        """
        return unknown if self.value is None else render(self.value)

    def explain(self) -> str:
        """Why the field's value is not known (empty when it is known)."""
        widths = "/".join(str(w) for w in sorted(set(self.widths)))
        if self.source == "runtime-load":
            where = f"{self.load_from:#x}" if self.load_from is not None else "an unknown address"
            return f"is stored at run time from the global at {where}"
        if self.source == "runtime-unknown":
            return "is stored at run time from an unresolved value"
        if self.source == "runtime-ambiguous":
            stored = ", ".join(c.describe() for c in self.candidates)
            return f"is stored at run time with {len(self.candidates)} different values ({stored})"
        if self.source == "runtime-partial":
            return f"is written at run time by {widths}-byte stores that cannot be assembled into one value"
        return ""


@dataclass(frozen=True, slots=True)
class CallSite:
    """A call to one API of the table, as the adapter found it."""

    api: str
    address: int
    function: str = ""
    function_start: Optional[int] = None
    args: Tuple[ArgValue, ...] = ()
    #: The constant address the call's return value is stored to right after the call, if any.
    result_slot: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.api, str) or not self.api:
            raise TypeError("CallSite.api must be a non-empty string")
        if not isinstance(self.address, int) or isinstance(self.address, bool) or self.address < 0:
            raise TypeError("CallSite.address must be a non-negative int")
        if not all(isinstance(a, ArgValue) for a in self.args):
            raise TypeError("CallSite.args must hold ArgValue records")

    def arg(self, index: Optional[int]) -> ArgValue:
        if index is None or index < 0 or index >= len(self.args):
            return UNKNOWN
        return self.args[index]


@dataclass(slots=True)
class CallbackRef:
    """A callback address a registration hands to the kernel.

    ``uncertain`` is empty for a callback the analysis found in exactly one way; otherwise
    it says why the kernel may never receive it (the field or the array entry that holds
    it is also written at run time, it is one of several stored values, ...).  Only a
    callback with the source ``static`` and no ``uncertain`` reason is a plain fact (see
    :func:`is_fact`); the report marks every other one.
    """

    role: str
    address: int
    detail: str = ""
    source: str = "static"
    uncertain: str = ""


#: :attr:`CallbackRef.source` values whose address is the one value the analysis found for the field (the image
#: bytes, or a single constant stored at run time).  A callback with another source (several stored values, image
#: bytes that may change at run time) or with an ``uncertain`` reason is only a possible callback.
SINGLE_VALUE_SOURCES = ("static", "runtime", "runtime-composed")


def is_fact(callback: CallbackRef) -> bool:
    """Whether ``callback`` may be shown as a plain fact: verified static image bytes, nothing uncertain."""
    return callback.source == "static" and not callback.uncertain


#: The sources :func:`is_confirmed` accepts: the single-value sources plus image bytes in writable (or not known)
#: memory.  Most drivers keep their registration structures in ``.data``; such a value is what the image holds when
#: the driver is loaded, the report marks its source, and the function plan notes it (see ``naming``).
CONFIRMED_SOURCES = SINGLE_VALUE_SOURCES + ("image-writable",)


def is_confirmed(callback: CallbackRef) -> bool:
    """Whether the function at ``callback`` may be created, renamed and typed as that callback.

    The single gate of every edit made to the view for a callback: a value found in
    exactly one way (:data:`CONFIRMED_SOURCES`) with no ``uncertain`` reason.  A value
    that a store may replace, one of several stored values, or an entry of an array whose
    length or position is set at run time is never treated as confirmed.
    """
    return not callback.uncertain and callback.source in CONFIRMED_SOURCES


@dataclass
class Registration:
    site: CallSite
    kind: str
    group: str
    callbacks: List[CallbackRef] = field(default_factory=list)
    #: Identities an unregistration can match (``("load", slot)``, ``("const", addr)``, ``("guid", text)``).
    identities: List[Tuple[str, Any]] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    unresolved: List[str] = field(default_factory=list)
    #: Set by pairing: ``paired``, ``unpaired`` or ``undetermined``.
    status: str = "undetermined"
    #: The first :data:`~.pairing.MAX_PAIRED_LISTED` matching unregistrations (indexes); ``paired_count`` has them all.
    paired_with: List[int] = field(default_factory=list)
    paired_count: int = 0
    status_reason: str = ""
    #: Identities of which the registration uses exactly one, not known which (a callout key set at run time, and
    #: the key in the image): a pairing through only some of them is undetermined, never ``paired``.
    identity_alternatives: List[Tuple[str, Any]] = field(default_factory=list)
    #: Identities that may not be the ones used at run time (a callout key read while the run-time stores into it
    #: could not all be read): pairing never decides the registration through them alone (as for
    #: :attr:`Unregistration.uncertain`), so it is never ``paired`` through them and never ``unpaired`` while an
    #: unregistration of its group names that kind of identity.
    uncertain_identities: List[Tuple[str, Any]] = field(default_factory=list)
    #: False for a Ps* call whose Remove flag is not a constant (the call may also unregister).
    remove_flag_resolved: bool = True


@dataclass
class Unregistration:
    site: CallSite
    group: str
    identity: Optional[Tuple[str, Any]] = None
    notes: List[str] = field(default_factory=list)
    #: True only when it certainly undoes a registration (one that pairing made ``paired`` through an identity that is
    #: neither an alternative nor doubtful); see :func:`match_state`, the single rendering.
    matched: bool = False
    #: Why ``identity`` may not be the one used at run time (empty: it is).  Pairing treats such an unregistration
    #: as unresolved: it may undo any registration of its group, and never makes one ``paired`` or ``unpaired``.
    uncertain: str = ""
    #: True when it names an identity a registration MAY be registered with (a callout key set at run time or read
    #: while run-time stores were lost): the match is possible, never shown as a fact.
    possible_match: bool = False


#: The :func:`match_state` values: a certain match, a possible one, none found.
MATCH_STATES = ("yes", "possible", "no")


def match_state(unregistration: "Unregistration") -> str:
    """Whether ``unregistration`` undoes a registration: ``yes`` (certain), ``possible`` or ``no``.

    The single answer every rendering uses (the report column, the JSON, the site comment),
    so a match that the registration side leaves ``undetermined`` is never shown as a fact.
    """
    if unregistration.matched:
        return "yes"
    return "possible" if unregistration.possible_match else "no"


@dataclass
class Inventory:
    registrations: List[Registration] = field(default_factory=list)
    unregistrations: List[Unregistration] = field(default_factory=list)
    callback_objects: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    #: True when a cap stopped the analysis early; counts are then lower bounds.
    partial: bool = False

    @property
    def empty(self) -> bool:
        return not self.registrations and not self.unregistrations

    def callbacks(self) -> List[Tuple[Registration, CallbackRef]]:
        return [(reg, cb) for reg in self.registrations for cb in reg.callbacks]

    def unpaired(self) -> List[Registration]:
        return [reg for reg in self.registrations if reg.status == "unpaired"]
