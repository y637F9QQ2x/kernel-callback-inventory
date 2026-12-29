"""Plan names and prototypes for the functions at callback addresses.

Only default-named functions (``sub_<hex>``, or no function yet) are renamed,
to ``<Stem>_<ADDRESS>`` (for example ``ProcessNotify_1400012A0``); a function
whose name came from a user, a PDB or an export is never renamed.  A name this
plugin gave in an earlier scan counts as default, so a rescan can update it.
A function whose current name cannot be read (the caller's ``name_of`` raises or
returns :data:`UNREADABLE_NAME`) is never treated as default named: it is neither
renamed nor retyped, and its plan says why.

Only a confirmed callback (:func:`~.model.is_confirmed`: the one value the analysis
found for its field, nothing uncertain) names, types or creates a function.  A function
whose every use is a possible callback (an image value a run-time store may replace, one
of several stored values, an entry of an array whose count, pointer or terminator is
also set at run time) gets a plan with ``confirmed`` False: it is listed in the report,
and nothing is created, renamed or typed for it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

from .api_table import ROLES, role
from .bounds import Bounded, at_least
from .model import Inventory, is_confirmed

__all__ = ["MAX_FUNCTIONS", "UNREADABLE_NAME", "FunctionPlan", "is_default_name", "plan_functions", "shown_name",
           "stem_for"]

#: Most callback functions planned (named) in one scan; more are reported with an "at least N" count.
MAX_FUNCTIONS = 100_000
#: Cancellation is polled every this many callbacks or functions.
_POLL_EVERY = 64

_DEFAULT_NAME = re.compile(r"^sub_[0-9a-fA-F]+$")
_OWN_NAME = re.compile(r"^(?P<stem>[A-Za-z][A-Za-z0-9]*)_(?P<addr>[0-9A-F]+)$")
_FLT_MAJOR = re.compile(r"^IRP_MJ_[A-Z_]+$")
#: Stem of a function that serves roles with different stems.
MIXED_STEM = "KernelCallback"
#: The current name of a function whose name could not be read.  It is not a default name, so such a
#: function is neither renamed nor retyped (a failed read never overwrites a user, PDB or export name).
UNREADABLE_NAME = "(name not readable)"
#: The plan note of a function whose current name could not be read.
UNREADABLE_NOTE = "its current name could not be read, so it was neither renamed nor retyped"
#: The plan note of a function that is only a possible callback.
UNCONFIRMED_NOTE = ("only a possible callback (its value may be replaced at run time, is one of several stored values, "
                    "or its array entry is conditional), so no function was created, renamed or typed")
#: The plan note of a confirmed callback read from image memory that may be written at run time.
WRITABLE_NOTE = "read from image memory that may be written at run time; named and typed from its image value"


def _camel(major_name: str) -> str:
    return "".join(part.capitalize() for part in major_name[len("IRP_MJ_"):].split("_"))


def stem_for(role_name: str, detail: str = "") -> str:
    """The default-name stem for one use of a function (``FltPreCreate`` for an IRP_MJ_CREATE pre-callback)."""
    spec = role(role_name)
    if role_name in ("flt_pre", "flt_post") and _FLT_MAJOR.match(detail or ""):
        return ("FltPre" if role_name == "flt_pre" else "FltPost") + _camel(detail)
    return spec.stem


def _own_stems() -> Tuple[str, ...]:
    return tuple({spec.stem for spec in ROLES.values()} | {MIXED_STEM})


def is_default_name(name: Optional[str], address: int,
                    given: Optional[Collection[Tuple[int, str]]] = None) -> bool:
    """Whether ``name`` may be replaced: none, ``sub_<hex>``, or a name this plugin gave ``address``.

    ``given``: the ``(address, name)`` pairs this plugin is recorded to have given (the
    stored state of earlier scans).  When it is passed, a name in the plugin's own pattern
    (``<Stem>_<ADDRESS>``) is replaceable only if it is recorded there, so a user who picked
    such a name keeps it; pass an empty collection when the record could not be read.
    ``None`` (no record known) judges by the pattern alone.
    """
    if not name:
        return True
    if _DEFAULT_NAME.match(name):
        return True
    own = _OWN_NAME.match(name)
    if own is None or int(own.group("addr"), 16) != address:
        return False
    stem = own.group("stem")
    if not (stem in _own_stems() or stem.startswith(("FltPre", "FltPost"))):
        return False
    return given is None or (address, name) in given


@dataclass
class FunctionPlan:
    address: int
    roles: List[str] = field(default_factory=list)
    stems: List[str] = field(default_factory=list)
    current_name: Optional[str] = None
    new_name: Optional[str] = None
    #: The role whose prototype to apply, or ``None`` when the uses disagree.
    prototype_role: Optional[str] = None
    #: Whether the current name may be replaced (and a prototype applied).
    default_named: bool = True
    notes: List[str] = field(default_factory=list)
    #: Whether one use of the function is a confirmed callback; when False nothing is created, renamed or typed.
    confirmed: bool = True
    #: What became of ``new_name`` in the view: ``None`` (the plan was not applied), ``True`` (the function was
    #: renamed), ``False`` (it was not: renaming is off, no function exists, the rename failed or was cancelled).
    renamed: Optional[bool] = None
    #: Whether the prototype of ``prototype_role`` was applied (``None``: the plan was not applied).
    typed: Optional[bool] = None


#: The plan note of a planned name that the view never received.
NOT_RENAMED_NOTE = "the planned name {name} was not applied (renaming is off, no function exists there, or the rename " \
    "failed or was cancelled); the current name is shown"
#: The plan note of a planned name of a plan that was not applied to the view at all.
PLANNED_NOTE = "planned name; not applied to the view"


def shown_name(plan: FunctionPlan) -> Tuple[Optional[str], Optional[str]]:
    """``(name to show, note or None)`` of a plan; the single place a report names a callback function.

    A planned name is shown as the function's name only when the view received it
    (``renamed`` True); when the apply did not rename the function the current name is
    shown with a note; a plan that was never applied shows the planned name marked as
    planned.  So no report states a rename that was never made.
    """
    if plan.new_name is None:
        return plan.current_name, None
    if plan.renamed is True:
        return plan.new_name, None
    if plan.renamed is False:
        return plan.current_name, NOT_RENAMED_NOTE.format(name=plan.new_name)
    return plan.new_name, PLANNED_NOTE


def _prototype_key(role_name: str) -> str:
    return role(role_name).returns[0] + "(" + ",".join(p[0] for p in role(role_name).params) + ")"


def plan_functions(inventory: Inventory, name_of: Callable[[int], Optional[str]], *,
                   cancelled: Optional[Callable[[], bool]] = None,
                   problems: Optional[List[str]] = None,
                   given: Optional[Collection[Tuple[int, str]]] = None) -> List[FunctionPlan]:
    """One plan per distinct callback address, sorted by address.

    Each plan reads one name through ``name_of`` (a Binary Ninja read in the adapter), so
    the functions run through :class:`Bounded`: at most :data:`MAX_FUNCTIONS` are planned
    and cancellation is polled; a cap or a cancel appends an "at least N" message to
    ``problems`` (and no name is read after a cancel).  ``given``: the names this plugin is
    recorded to have given (see :func:`is_default_name`); only those of its own-pattern
    names are replaced.
    """
    found: List[str] = [] if problems is None else problems
    uses: Dict[int, List[Tuple[str, str]]] = {}
    #: The confirmed uses of each address (role, detail, source): only they name and type the function.
    confirmed: Dict[int, List[Tuple[str, str, str]]] = {}
    callbacks = Bounded(inventory.callbacks(), cancelled=cancelled, poll_every=_POLL_EVERY,
                        on_cancel=lambda count: found.append(
                            f"planning the callback functions was cancelled after {count} callbacks; no function "
                            "was planned (named or typed)"))
    for _registration, callback in callbacks:
        uses.setdefault(callback.address, []).append((callback.role, callback.detail))
        if is_confirmed(callback):
            confirmed.setdefault(callback.address, []).append((callback.role, callback.detail, callback.source))
    if callbacks.was_cancelled:
        return []
    addresses = sorted(uses)
    functions = Bounded(addresses, cap=MAX_FUNCTIONS, cancelled=cancelled, poll_every=_POLL_EVERY,
                        on_cap=lambda cap: found.append(
                            f"{at_least(len(addresses), 'callback functions')} were found; only the first {cap} "
                            "were planned (named and typed)"),
                        on_cancel=lambda count: found.append(
                            "planning the callback functions was cancelled; "
                            f"{at_least(len(addresses) - count, 'callback functions')} were not planned"))
    plans: List[FunctionPlan] = []
    for address in functions:
        entries = [(r, d) for r, d, _source in confirmed[address]] if address in confirmed else uses[address]
        roles = sorted({role_name for role_name, _ in entries})
        stems = sorted({stem_for(role_name, detail) for role_name, detail in entries})
        plan = FunctionPlan(address, roles, stems)
        if address not in confirmed:
            plan.confirmed = plan.default_named = False
            plan.notes.append(UNCONFIRMED_NOTE)
            plans.append(plan)
            continue
        try:
            plan.current_name = name_of(address)
        except Exception:  # an unreadable name is never "default": a user, PDB or export name must survive
            plan.current_name = UNREADABLE_NAME
        stem = _choose_stem(roles, stems)
        plan.default_named = (plan.current_name != UNREADABLE_NAME
                              and is_default_name(plan.current_name, address, given))
        if plan.current_name == UNREADABLE_NAME:
            plan.notes.append(UNREADABLE_NOTE)
        elif plan.default_named:
            wanted = f"{stem}_{address:X}"
            if wanted != plan.current_name:
                plan.new_name = wanted
        else:
            plan.notes.append(f"kept the existing name {plan.current_name}")
        if {source for _r, _d, source in confirmed[address]} == {"image-writable"}:
            plan.notes.append(WRITABLE_NOTE)
        keys = {_prototype_key(role_name) for role_name in roles}
        if len(keys) == 1:
            plan.prototype_role = roles[0]
        else:
            plan.notes.append("used in roles with different prototypes (" + ", ".join(roles) + "); no type applied")
        plans.append(plan)
    return plans


def _choose_stem(roles: Sequence[str], stems: Sequence[str]) -> str:
    if len(stems) == 1:
        return stems[0]
    if set(roles) == {"flt_pre"}:
        return role("flt_pre").stem
    if set(roles) == {"flt_post"}:
        return role("flt_post").stem
    bases = {role(r).stem for r in roles}
    if len(bases) == 1:
        return bases.pop()
    return MIXED_STEM
