"""Binary Ninja glue: find the registration call sites, feed the core and annotate the view.

Every Binary Ninja access is guarded: a view whose analysis is missing or
whose API differs yields fewer findings, never an exception that escapes a
command.  Reads of IL objects (instructions, calls, references) go through
:func:`_guarded`, so one failing attribute costs one value, not the scan.  Every read that fails and every cap that drops data goes through
:class:`Losses`: it is logged at warn level, named in the report and marks the
inventory partial.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import re
from collections import deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Set, Tuple, TypeVar, Union

import binaryninja as bn

from .core.api_table import canonical_api, prototype
from .core.bounds import Bounded, at_least
from .core.inventory import analyze
from .core.memory import Memory, StoreLoss
from .core.model import UNKNOWN, ArgValue, CallSite, Inventory, is_fact, match_state
from .core.naming import UNREADABLE_NAME, FunctionPlan, is_default_name, plan_functions
from .core.report import json_text, markdown_report, plaintext_report

__all__ = [
    "COMMENT_PREFIX",
    "LOGGER_NAME",
    "METADATA_KEY",
    "TAG_TYPE",
    "ApplyOptions",
    "ApplyResult",
    "Problems",
    "ScanResult",
    "apply_results",
    "arg_value",
    "collect_sites",
    "find_api_targets",
    "log",
    "remove_annotations",
    "runtime_stores",
    "scan",
    "show_message",
    "show_report",
    "has_stored_state",
    "store_state",
    "stored_state",
    "ui_enabled",
]

LOGGER_NAME = "Kernel Callback Inventory"
METADATA_KEY = "kernel_callback_inventory.state"
#: A one-integer marker stored next to the state, so that a menu check never loads the whole report.
MARKER_KEY = "kernel_callback_inventory.has_state"
METADATA_FORMAT = "kernel-callback-inventory-state"
#: How every message about a stored state that cannot be read begins.
UNREADABLE_STATE = "the stored state of earlier scans cannot be read"
METADATA_VERSION = 1
COMMENT_PREFIX = "[kcb]"
TAG_TYPE = "Kernel Callback"
#: One line of the plugin's own tag data (see :func:`_site_comments`): ``<API>: registers N callbacks; pairing X``
#: (optionally ``; N unresolved``) or ``<API>: unregisters (<group>); matches ...``.
_OWN_TAG_LINE = (r"[A-Za-z0-9_]+: (?:registers \d+ callbacks?(?: \(\d+ of them only possible\))?; pairing [a-z]+"
                 r"(?:; \d+ unresolved)?|"
                 r"unregisters \([^()]*\); (?:matches a registration|may match a registration \(undetermined\)|"
                 r"matches no registration found))")
#: The site comment of an unregistration for each ``match_state`` (a possible match is never stated as a fact).
_MATCH_COMMENT = MappingProxyType({"yes": "matches a registration",
                                   "possible": "may match a registration (undetermined)",
                                   "no": "matches no registration found"})
#: The data of a tag the plugin added: one or more of its lines joined with "; ".
OWN_TAG = re.compile(rf"{_OWN_TAG_LINE}(?:; {_OWN_TAG_LINE})*")
TAG_ICON = "KC"
#: Upper bounds on the scan (each logs at warn level and marks the inventory partial when reached).
MAX_SYMBOLS = 2_000_000
MAX_REFS = 200_000
#: Most view comments searched for the plugin's lines by 'Remove Annotations' (the recorded sites are always cleaned).
MAX_COMMENT_SCAN = 2_000_000
MAX_STORE_REFS = 1024
#: Longest chain of jump thunks followed back from an import (thunk of a thunk ...).
MAX_THUNK_DEPTH = 4
#: Instructions after a call searched for the store of its return value.
RESULT_STORE_WINDOW = 8
#: Depth bound when following a variable to its definition.
MAX_VALUE_DEPTH = 4
#: Most dominators of one basic block looked at when checking that a definition dominates a use.
MAX_DOMINATORS = 4096
#: Deepest MLIL expression tree searched for calls (deeper sub-expressions are not searched; counted as a cap).
MAX_CALL_DEPTH = 64
#: How often (in references) the progress text is refreshed; cancellation is polled every reference.
PROGRESS_EVERY = 32
#: How often (in symbols) the symbol scan polls for cancellation.
SYMBOL_POLL_EVERY = 4096
#: Most callback functions planned and most call sites annotated by one apply, and most records one remove
#: processes per kind (each far above what a driver holds; more is reported as a cap with "at least N").
MAX_APPLY = 100_000

_IMPORT_SYMBOL_TYPES = ("ImportAddressSymbol", "ImportedFunctionSymbol", "ExternalSymbol", "ImportedDataSymbol")
_CONST_OPS = ("MLIL_CONST", "MLIL_CONST_PTR", "MLIL_IMPORT", "MLIL_EXTERN_PTR")
_CONSTANT_VALUE_TYPES = ("ConstantValue", "ConstantPointerValue", "ImportedAddressValue")
_PASS_THROUGH_OPS = ("MLIL_ZX", "MLIL_SX", "MLIL_LOW_PART")
_CALL_OPS = ("MLIL_CALL", "MLIL_CALL_UNTYPED", "MLIL_TAILCALL", "MLIL_TAILCALL_UNTYPED", "MLIL_JUMP")
_TAIL_OPS = ("MLIL_TAILCALL", "MLIL_TAILCALL_UNTYPED", "MLIL_JUMP")
#: Most instructions of a function that is treated as a jump thunk.
_THUNK_INSTRUCTIONS = 2

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]


# logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


class Losses:
    """Every failed Binary Ninja read and every cap that dropped data during one scan.

    A cap is logged at warn level when it is hit; a failing read is logged at warn
    level the first time per kind and counted.  :meth:`finish` turns the counts into
    report warnings ("at least N").  ``partial`` is set by any loss.
    """

    def __init__(self) -> None:
        self.warnings: List[str] = []
        self.partial = False
        self._failures: Dict[str, int] = {}
        self._caps: Dict[str, int] = {}

    def capped(self, what: str) -> None:
        """Count one hit of a per-element cap (``what`` names it); the first hit per kind is logged at warn level.

        The single sink of every cap reached deep inside value resolution, where a warning
        per hit would flood the report: :meth:`finish` turns the counts into one "at least
        N" warning per kind, and ``partial`` is set.
        """
        count = self._caps.get(what, 0)
        self._caps[what] = count + 1
        self.partial = True
        if count == 0:
            log("warn", f"{what}; the results that depend on it may be missing")

    def cap(self, message: str) -> None:
        log("warn", message)
        self.warnings.append(message)
        self.partial = True

    def failed(self, what: str, exc: BaseException) -> None:
        count = self._failures.get(what, 0)
        self._failures[what] = count + 1
        self.partial = True
        if count == 0:
            log("warn", f"{what} failed ({type(exc).__name__}: {exc}); the results that depend on it are missing")

    def finish(self) -> List[str]:
        """Add one warning per kind of failed read; returns all warnings."""
        for what, count in sorted(self._failures.items()):
            self.warnings.append(f"{what} failed {count} time{'s' if count != 1 else ''}; at least {count} "
                                 "call sites, arguments or values may be missing from this inventory")
        for what, count in sorted(self._caps.items()):
            self.warnings.append(f"{what} ({count} time{'s' if count != 1 else ''}); at least {count} call sites, "
                                 "arguments or values may be missing or unresolved in this inventory")
        self._failures.clear()
        self._caps.clear()
        return self.warnings


#: What a failed step was: a description (``"<what> failed (<error>)"``) or a function that words the whole message.
What = Union[str, Callable[[BaseException], str]]


class Problems(Losses):
    """The problems of one apply or remove: each failed step is a warning line at once, logged at warn level.

    Unlike a scan's :class:`Losses` (counted per kind), every failure of an edit is
    listed, because each one names the element (a function, a site, a name) that was
    skipped.  ``warnings`` may be a caller's list (``ApplyResult.warnings``).
    """

    def __init__(self, warnings: Optional[List[str]] = None) -> None:
        super().__init__()
        if warnings is not None:
            self.warnings = warnings

    def failed(self, what: What, exc: BaseException) -> None:  # type: ignore[override]
        message = what(exc) if callable(what) else f"{what} failed ({type(exc).__name__}: {exc})"
        self.note(message)

    def note(self, message: str) -> None:
        """Record a problem that is not an exception (a missing function, a cap, a cancel)."""
        log("warn", message)
        self.warnings.append(message)
        self.partial = True


#: The :class:`Losses` of the scan in progress.  Helpers deep inside value resolution (``arg_value``,
#: thunk detection) report through it, so a read they cannot do is never swallowed even where no
#: ``losses`` argument reaches them.
_ACTIVE_LOSSES: "contextvars.ContextVar[Optional[Losses]]" = contextvars.ContextVar(
    "kernel_callback_inventory_losses", default=None)


@contextlib.contextmanager
def _collecting(losses: Losses) -> Iterator[Losses]:
    """Make ``losses`` the target of every failure reported without an explicit ``losses`` inside the block."""
    token = _ACTIVE_LOSSES.set(losses)
    try:
        yield losses
    finally:
        _ACTIVE_LOSSES.reset(token)


def _capped(losses: Optional[Losses], what: str) -> None:
    """The single sink of every per-element cap: counted in ``losses`` (else the active scan's), never silent.

    Outside a scan, with no ``losses``, the cap is still logged at warn level.
    """
    target = losses if losses is not None else _ACTIVE_LOSSES.get()
    if target is not None:
        target.capped(what)
    else:
        log("warn", f"{what}; the results that depend on it may be missing")


def _failed(losses: Optional[Losses], what: What, exc: BaseException) -> None:
    """The single sink of every failed Binary Ninja read: counted in ``losses`` (else the active scan's).

    Outside a scan, with no ``losses``, the failure is still logged at warn level.
    """
    target = losses if losses is not None else _ACTIVE_LOSSES.get()
    if target is not None:
        target.failed(what, exc)  # type: ignore[arg-type]
    elif callable(what):
        log("warn", what(exc))
    else:
        log("warn", f"{what} failed ({type(exc).__name__}: {exc}); the results that depend on it are missing")


_T = TypeVar("_T")


def _guarded(losses: Optional[Losses], what: What, read: Callable[[], _T], default: _T) -> _T:
    """``read()``, or ``default`` when it raises; the failure is reported through ``losses``.

    The single guard around every per-element access of Binary Ninja (a read of an IL
    object, a function, a symbol, a segment; an edit of a name, a type, a comment, a
    tag): a failure costs that one element, is logged at warn level, is recorded in
    ``losses`` (a scan's :class:`Losses` or an edit's :class:`Problems`) and never stops
    the scan, the apply or the remove.
    """
    try:
        return read()
    except Exception as exc:
        _failed(losses, what, exc)
        return default


# MLIL values


def _op(expr: Any) -> str:
    operation = getattr(expr, "operation", None)
    name = getattr(operation, "name", None) or str(operation)
    return str(name).rsplit(".", 1)[-1]


def _int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _register_value(expr: Any) -> Tuple[str, Optional[int]]:
    """``(type name, value)`` of the expression's possible value (``("", None)`` when absent)."""
    try:
        boxed = getattr(expr, "value", None)
    except Exception as exc:
        _failed(None, "reading the possible value of an IL expression", exc)
        return "", None
    kind = getattr(boxed, "type", None)
    kind_name = (getattr(kind, "name", None) or str(kind)).rsplit(".", 1)[-1]
    return kind_name, _int(getattr(boxed, "value", None))


def _const_address(expr: Any) -> Optional[int]:
    """The constant address ``expr`` computes (a constant, or a constant plus a constant offset)."""
    op = _op(expr)
    if op in _CONST_OPS:
        base = _int(getattr(expr, "constant", None))
        offset = _int(getattr(expr, "offset", 0)) if op == "MLIL_EXTERN_PTR" else 0
        return None if base is None else base + (offset or 0)
    if op == "MLIL_ADD":
        left = _const_address(getattr(expr, "left", None))
        right = _const_address(getattr(expr, "right", None))
        if left is not None and right is not None:
            return left + right
    return None


def arg_value(expr: Any, depth: int = 0) -> ArgValue:
    """Classify an MLIL argument: a constant, a load from a constant address, a stack address, or unknown."""
    if expr is None or depth > MAX_VALUE_DEPTH:
        return UNKNOWN
    op = _op(expr)
    if op in _CONST_OPS or op == "MLIL_ADD":
        address = _const_address(expr)
        if address is not None and address >= 0:
            return ArgValue("const", address)
    if op in ("MLIL_ADDRESS_OF", "MLIL_ADDRESS_OF_FIELD"):
        return ArgValue("stack", 0)
    if op in ("MLIL_LOAD", "MLIL_LOAD_STRUCT"):
        address = _const_address(getattr(expr, "src", None))
        if address is not None:
            offset = _int(getattr(expr, "offset", 0)) if op == "MLIL_LOAD_STRUCT" else 0
            return ArgValue("load", address + (offset or 0))
        return UNKNOWN
    if op in _PASS_THROUGH_OPS:
        return arg_value(getattr(expr, "src", None), depth + 1)
    kind, value = _register_value(expr)
    if kind in _CONSTANT_VALUE_TYPES and value is not None and value >= 0:
        return ArgValue("const", value)
    if kind == "StackFrameOffset":
        return ArgValue("stack", 0)
    if op == "MLIL_VAR":
        definition = _single_definition(expr)
        if definition is not None:
            return arg_value(getattr(definition, "src", None), depth + 1)
    return UNKNOWN


def _single_definition(expr: Any) -> Any:
    """The one ``MLIL_SET_VAR`` that defines the variable ``expr`` reads, only when it DOMINATES the use.

    A variable assigned on one path only (and otherwise an incoming parameter or an
    earlier value) has one definition too, but that value is not the one every
    execution sees: without dominance it is never followed (the value is unknown, never a
    constant picked by linear IL order).  A failed read is reported and unknown.
    """
    try:
        getter = getattr(getattr(expr, "function", None), "get_var_definitions", None)
        if not callable(getter):
            return None
        definitions = list(itertools.islice(getter(getattr(expr, "src", None)) or (), 2))
    except Exception as exc:
        _failed(None, "reading the definitions of an IL variable", exc)
        return None
    if len(definitions) != 1 or _op(definitions[0]) != "MLIL_SET_VAR":
        return None
    try:
        dominates = _dominates(definitions[0], expr)
    except Exception as exc:
        _failed(None, "checking that a variable definition dominates its use", exc)
        return None
    return definitions[0] if dominates else None


def _dominates(definition: Any, use: Any) -> bool:
    """Whether the instruction ``definition`` runs before ``use`` on every path (strict dominance); unknown is False.

    Same basic block: the definition comes first.  Otherwise its block is one of the
    dominators of the use's block (at most :data:`MAX_DOMINATORS` are looked at).
    """
    def_index, use_index = _int(getattr(definition, "instr_index", None)), _int(getattr(use, "instr_index", None))
    def_block, use_block = getattr(definition, "il_basic_block", None), getattr(use, "il_basic_block", None)
    if def_index is None or use_index is None or def_block is None or use_block is None:
        return False
    def_start = _int(getattr(def_block, "start", None))
    if def_start is None:
        return False
    if def_start == _int(getattr(use_block, "start", None)):
        return def_index < use_index
    dominators = itertools.islice(getattr(use_block, "dominators", None) or (), MAX_DOMINATORS + 1)
    for looked, block in enumerate(dominators):
        if looked >= MAX_DOMINATORS:
            # More dominators than the cap: the answer is unknown (False, so the value is not followed), never silent.
            _capped(None, f"a basic block has more than {MAX_DOMINATORS} dominators, so whether a variable definition "
                          "dominates its use was not decided and the variable was left unresolved")
            return False
        if _int(getattr(block, "start", None)) == def_start:
            return True
    return False


# call sites


def _first_name(obj: Any, attributes: Tuple[str, ...], strict: bool) -> str:
    """The first non-empty string among ``obj``'s ``attributes``; ``""`` when there is none.

    The single reader of every name.  ``strict`` (a name that decides whether a function
    may be renamed) re-raises the first failed read even when a later attribute answers;
    otherwise a failed read is re-raised only when no attribute gave a name.
    """
    error: Optional[BaseException] = None
    for attribute in attributes:
        try:
            value = getattr(obj, attribute, None)
        except Exception as exc:
            if strict:
                raise
            error = error or exc
            continue
        if isinstance(value, str) and value:
            return value
    if error is not None:
        raise error
    return ""


def _symbol_name(symbol: Any) -> str:
    """The symbol's raw name, else its name; ``""`` when it has none (a failed read of both is reported)."""
    try:
        return _first_name(symbol, ("raw_name", "name"), strict=False)
    except Exception as exc:
        _failed(None, "reading a symbol name", exc)
        return ""


def _symbol_type(symbol: Any) -> str:
    kind = getattr(symbol, "type", None)
    return (getattr(kind, "name", None) or str(kind)).rsplit(".", 1)[-1]


#: The answer of a guarded read that failed (distinct from a ``None`` the view returned).
_FAILED: Any = object()


def find_api_targets(bv, warnings: Optional[List[str]] = None, cancelled: Cancelled = None) -> Dict[int, str]:
    """Address -> API name for every imported (or local, exactly named) function of the table.

    The symbols are read one at a time (never more than :data:`MAX_SYMBOLS` are looked at)
    and cancellation is polled every :data:`SYMBOL_POLL_EVERY` symbols.
    """
    targets: Dict[int, str] = {}

    def lost(message: str) -> Dict[int, str]:
        log("warn", message)
        if warnings is not None:
            warnings.append(message)
        return targets

    getter = getattr(bv, "get_symbols", None)
    if not callable(getter):
        return lost("the view cannot list its symbols; no registration API was searched for")
    try:
        listed = getter() or ()
    except Exception as exc:
        return lost(f"could not list the symbols ({exc}); no registration API was searched for")
    symbols = Bounded(
        listed, cap=MAX_SYMBOLS, cancelled=cancelled, poll_every=SYMBOL_POLL_EVERY,
        on_cap=lambda cap: lost(f"the symbol scan stopped at {cap} symbols ({at_least(cap + 1, 'symbols')} exist); "
                                "at least some registration APIs may have been missed"),
        on_cancel=lambda count: lost(f"the symbol scan was cancelled after {count} symbols; at least some "
                                     "registration APIs may have been missed"),
        on_error=lambda count, exc: lost(f"listing the symbols failed after {count} symbols ({exc}); at least some "
                                         "registration APIs may have been missed"))
    unreadable = 0
    for symbol in symbols:
        try:
            _target_of(symbol, targets)
        except Exception as exc:  # one unreadable symbol costs that symbol, never the scan
            unreadable += 1
            if unreadable == 1:
                log("warn", f"reading a symbol failed ({type(exc).__name__}: {exc}); it was skipped")
    if unreadable:
        lost(f"{unreadable} symbol{'s' if unreadable != 1 else ''} could not be read and "
             f"{'were' if unreadable != 1 else 'was'} skipped; up to {unreadable} registration "
             f"API{'s' if unreadable != 1 else ''} may have been missed")
    return targets


def _target_of(symbol: Any, targets: Dict[int, str]) -> None:
    """Add ``symbol`` to ``targets`` when it is a table API (a failing attribute read raises)."""
    kind = _symbol_type(symbol)
    imported = kind in _IMPORT_SYMBOL_TYPES
    if not imported and kind not in ("FunctionSymbol", "LibraryFunctionSymbol"):
        return
    for name in {_symbol_name(symbol), str(getattr(symbol, "name", "") or "")}:
        api = canonical_api(name, decorated=imported)
        address = _int(getattr(symbol, "address", None))
        if api is not None and address is not None:
            targets[address] = api
            return


def _mlil_at(function: Any, address: int, losses: Optional[Losses] = None) -> List[Any]:
    """The MLIL instructions the LLIL instruction at ``address`` maps to (none when unmapped).

    A failing read is reported through ``losses`` (it is not the same as "no instruction").
    """
    try:
        llil = function.get_llil_at(address)
        if llil is None:
            return []
        many = getattr(llil, "mlils", None)
        if many:
            return [m for m in list(many) if m is not None]
        single = getattr(llil, "mlil", None)
    except Exception as exc:
        _failed(losses, "reading the IL of a code reference", exc)
        return []
    return [] if single is None else [single]


def _is_parameter(expr: Any) -> bool:
    """Whether ``expr`` is a variable that the function never assigns (one of its incoming parameters)."""
    return _parameter_variable(expr) is not None


def _parameter_variable(expr: Any) -> Any:
    """The variable ``expr`` reads when the function never assigns it (an incoming parameter), else ``None``.

    Pass-through operators are unwrapped at most :data:`MAX_VALUE_DEPTH` deep (as in
    :func:`arg_value`), so a malformed or cyclic IL object never loops forever.
    """
    depth = 0
    while _op(expr) in _PASS_THROUGH_OPS:
        depth += 1
        if depth > MAX_VALUE_DEPTH:
            return None
        expr = getattr(expr, "src", None)
    if _op(expr) != "MLIL_VAR":
        return None
    try:
        variable = getattr(expr, "src", None)
        getter = getattr(getattr(expr, "function", None), "get_var_definitions", None)
        if variable is not None and callable(getter) and not list(getter(variable) or ()):
            return variable
    except Exception as exc:  # unknown: treat it as a real argument, so the call is recorded rather than dropped
        _failed(None, "reading the definitions of an IL variable", exc)
    return None


def _forwards_parameters(function: Any, call: Any) -> bool:
    """Whether ``call`` passes the function's own parameter ``i`` as its argument ``i``, for every argument.

    A wrapper that reorders, drops or replaces a parameter (``RegImg(unused, routine)
    { return PsSetLoadImageNotifyRoutine(routine); }``) is not a thunk: its callers'
    arguments are not the API's arguments in the same positions.  A failing read
    answers ``False``, so the call is recorded where it is rather than misread.
    """
    try:
        parameters = list(getattr(function, "parameter_vars", None) or ())
        params = _params(call)
    except Exception as exc:
        _failed(None, "reading the parameters of a possible jump thunk", exc)
        return False
    if len(params) > len(parameters):
        return False
    for position, param in enumerate(params):
        variable = _parameter_variable(param)
        if variable is None:
            return False
        try:
            if not variable == parameters[position]:
                return False
        except Exception as exc:
            _failed(None, "comparing the parameters of a possible jump thunk", exc)
            return False
    return True


def _is_thunk(function: Any, call: Any = None) -> bool:
    """A jump thunk: at most two MLIL instructions ending in a jump, or a tail call that forwards its parameters.

    A tail call qualifies only when argument ``i`` is the function's own parameter
    ``i`` (:func:`_forwards_parameters`).  A small wrapper that tail-calls the API with
    its own arguments (for example ``return FltUnregisterFilter(gFilterHandle)``) or
    with its parameters in other positions is not a thunk: its call is recorded where
    it is.
    """
    try:
        count = 0
        for _instruction in function.mlil.instructions:
            count += 1
            if count > _THUNK_INSTRUCTIONS:
                return False
        if count == 0:
            return False
    except Exception as exc:
        _failed(None, "reading the IL of a possible jump thunk", exc)
        return False
    try:
        if call is None or _op(call) == "MLIL_JUMP":
            return True
        return _forwards_parameters(function, call)
    except Exception as exc:  # unknown: not a thunk, so the call is recorded where it is rather than dropped
        _failed(None, "reading a possible jump thunk", exc)
        return False


def _forwarded(call: Any) -> Optional[int]:
    """How many arguments a thunk's call forwards (``None`` for a jump, which forwards all of them)."""
    if _op(call) == "MLIL_JUMP":
        return None
    return len(_guarded(None, "reading the arguments of a thunk call", lambda: _params(call), []))


def _call_dest_matches(call: Any, target: int) -> bool:
    dest = getattr(call, "dest", None)
    if _const_address(dest) == target:
        return True
    return _op(dest) == "MLIL_LOAD" and _const_address(getattr(dest, "src", None)) == target


def _calls_in(expr: Any, depth: int = 0, losses: Optional[Losses] = None) -> List[Any]:
    """Every MLIL call expression in ``expr``'s tree (bounded depth)."""
    found: List[Any] = []
    if expr is None or not hasattr(expr, "operation"):
        return found
    if depth > MAX_CALL_DEPTH:
        _capped(losses, f"an IL expression is nested deeper than {MAX_CALL_DEPTH} levels and the calls below that depth "
                        "were not searched")
        return found
    if _op(expr) in _CALL_OPS:
        found.append(expr)
    try:
        children = list(getattr(expr, "operands", None) or ())
    except Exception as exc:
        _failed(losses, "reading the operands of an IL instruction", exc)
        return found
    for child in children:
        for sub in (child if isinstance(child, (list, tuple)) else (child,)):
            if hasattr(sub, "operation"):
                found.extend(_calls_in(sub, depth + 1, losses))
    return found


def _params(call: Any) -> List[Any]:
    """The call's parameter expressions; a failing read raises (callers report it through :func:`_guarded`)."""
    params = getattr(call, "params", None)
    if params is not None and not isinstance(params, (list, tuple)):
        params = getattr(params, "src", None)
    return list(params or ())


def _result_slot(call: Any) -> Optional[int]:
    """The global the call's return value is stored to right after the call, if that store always follows it.

    Only the instructions after the call in the call's own basic block are searched
    (at most :data:`RESULT_STORE_WINDOW`): the call dominates them and they run every
    time it returns, so the slot is a fact, never a store picked by linear IL order
    on another path.  The first store of the result decides; a redefinition of the
    result variable before it ends the search.  A block that cannot be read gives no
    slot (unknown, never guessed).
    """
    outputs = list(getattr(call, "output", None) or ())
    function = getattr(call, "function", None)
    index = _int(getattr(call, "instr_index", None))
    if not outputs or function is None or index is None:
        return None
    block = getattr(call, "il_basic_block", None)
    end = _int(getattr(block, "end", None))
    if end is None:
        return None
    for position in range(index + 1, min(end, index + 1 + RESULT_STORE_WINDOW)):
        try:
            instruction = function[position]
        except IndexError:  # the end of the function; any other failure is reported by the caller's guard
            return None
        op = _op(instruction)
        if op in ("MLIL_SET_VAR", "MLIL_SET_VAR_FIELD") and getattr(instruction, "dest", None) in outputs:
            return None  # the result is overwritten before it is stored
        if op not in ("MLIL_STORE", "MLIL_STORE_STRUCT"):
            continue
        source = getattr(instruction, "src", None)
        if _op(source) != "MLIL_VAR" or getattr(source, "src", None) not in outputs:
            continue
        address = _const_address(getattr(instruction, "dest", None))
        if address is not None:
            offset = _int(getattr(instruction, "offset", 0)) if op == "MLIL_STORE_STRUCT" else 0
            return address + (offset or 0)
    return None


def _function_name(function: Any) -> str:
    try:
        symbol = getattr(function, "symbol", None)
        name = getattr(symbol, "name", None)
        if name:
            return str(name)
        return str(getattr(function, "name", "") or "")
    except Exception as exc:
        _failed(None, "reading the name of a function", exc)
        return ""


def _code_refs(bv, address: int, length: Optional[int] = None, losses: Optional[Losses] = None,
               limit: Optional[int] = None) -> List[Any]:
    """The code references to ``address`` (a range when ``length`` is given); a failing read is reported.

    With ``limit``, at most ``limit + 1`` references are taken from the view (one more
    than the caller keeps, so that it can tell that its cap was reached) and the rest
    are never loaded.
    """
    getter = getattr(bv, "get_code_refs", None)
    try:
        if not callable(getter):
            raise AttributeError("the view has no get_code_refs")
        def fetch(**extra: Any) -> Any:
            return getter(address, **extra) if length is None else getter(address, length, **extra)

        if limit is None:
            return list(fetch())
        keep = max(limit, 0) + 1
        try:
            refs = fetch(max_items=keep)  # the view itself stops there (Binary Ninja's ``max_items``)
        except TypeError as exc:  # a view without ``max_items``: no data is lost, the islice below still bounds it
            log("debug", f"get_code_refs does not take max_items ({exc}); the references are capped while read")
            refs = fetch()
        return list(itertools.islice(refs, keep))
    except Exception as exc:
        _failed(losses, "reading code references", exc)
        return []


@dataclass
class _Collector(Losses):
    sites: List[CallSite] = field(default_factory=list)
    refs: int = 0
    seen: Set[Tuple[str, int]] = field(default_factory=set)
    #: Whether a function is a jump thunk (by its start and the call's position), computed once per function.
    thunks: Dict[Tuple[Optional[int], Any, bool], bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Losses.__init__(self)

    def is_thunk(self, function: Any, call: Any) -> bool:
        """:func:`_is_thunk`, memoized per (function start, call address, whether the call is a jump)."""
        start = _int(getattr(function, "start", None))
        key = (start, _int(getattr(call, "address", None)), _op(call) == "MLIL_JUMP")
        if start is None:
            return _is_thunk(function, call)
        found = self.thunks.get(key)
        if found is None:
            found = self.thunks[key] = _is_thunk(function, call)
        return found

    def add(self, api: str, function: Any, call: Any, ref_address: int, forwarded: Optional[int] = None) -> None:
        """Record the call; each value that cannot be read is unknown (and a reported loss), never the site.

        ``forwarded`` (a call of a jump thunk) is how many leading arguments the thunk passes
        on to the API; the caller's later arguments are not the API's and are left out.
        """
        address = _guarded(self, "reading the address of a call", lambda: _int(getattr(call, "address", None)),
                           None) or ref_address
        if (api, address) in self.seen:
            return
        self.seen.add((api, address))
        params = _guarded(self, "reading the arguments of a call", lambda: _params(call), [])
        if forwarded is not None:
            params = params[:forwarded]
        args = tuple(_guarded(self, "reading a call argument", lambda p=param: arg_value(p), UNKNOWN)
                     for param in params)
        self.sites.append(CallSite(
            api=api, address=address, function=_function_name(function),
            function_start=_guarded(self, "reading the start of a function",
                                    lambda: _int(getattr(function, "start", None)), None),
            args=args,
            result_slot=_guarded(self, "reading where a call result is stored", lambda: _result_slot(call), None)))


def _classify_call(call: Any, target: int, function: Any,
                   is_thunk: Callable[[Any, Any], bool] = _is_thunk) -> Optional[Tuple[bool, bool, Optional[int]]]:
    """``None`` when ``call`` does not call ``target``; else (a jump thunk, a jump inside a larger function, start)."""
    if not _call_dest_matches(call, target):
        return None
    start = _int(getattr(function, "start", None))
    op = _op(call)
    thunk = op in _TAIL_OPS and start is not None and is_thunk(function, call)
    jump = op == "MLIL_JUMP" and not is_thunk(function, call)
    return thunk, jump, start


def collect_sites(bv, *, progress: Progress = None, cancelled: Cancelled = None) -> _Collector:
    """Every call of a table API in ``bv``, as :class:`CallSite` records.

    A call through a jump thunk (a tiny function that passes its own parameters on
    to the API in the same positions) is recorded at the thunk's callers, with only
    the arguments the thunk forwards, following chains of thunks up to
    :data:`MAX_THUNK_DEPTH`.  When a thunk has no caller in code (it is only
    referenced by data), or the chain is too deep, its own call is recorded, so a
    call is never dropped.
    """
    result = _Collector()
    with _collecting(result):
        return _collect(bv, result, progress, cancelled)


def _collect(bv, result: _Collector, progress: Progress, cancelled: Cancelled) -> _Collector:
    before = len(result.warnings)
    targets = find_api_targets(bv, result.warnings, cancelled)
    if len(result.warnings) > before:
        result.partial = True
    # (target, api, thunk depth, the thunk's own call recorded when no caller is found, the number of leading
    # arguments the thunk chain forwards to the API (None: all of them))
    queue: Deque[Tuple[int, str, int, Optional[Tuple[Any, Any, int]], Optional[int]]] = deque(
        (address, api, 0, None, None) for address, api in sorted(targets.items()))
    visited_thunks: Set[int] = set()
    #: (API, address) of each indirect jump to an API inside a function that is not a jump thunk.
    jumps: List[Tuple[str, int]] = []

    def stop_cancelled(_count: int) -> None:
        result.partial = True
        result.warnings.append("the scan was cancelled; the inventory is partial")

    while queue:
        target, api, thunk_depth, fallback, forwarded = queue.popleft()
        matched = 0
        refs = Bounded(
            _code_refs(bv, target, losses=result, limit=MAX_REFS - result.refs), cap=MAX_REFS - result.refs,
            cancelled=cancelled, poll_every=1, on_cancel=stop_cancelled,
            on_cap=lambda _cap: result.cap(f"the scan stopped at {MAX_REFS} code references "
                                           f"({at_least(MAX_REFS + 1, 'references')} were found); at least some call "
                                           "sites were missed"))
        for ref in refs:
            result.refs += 1
            if progress is not None and result.refs % PROGRESS_EVERY == 0:
                progress(f"Reading call sites ({len(result.sites)} found)")
            function, ref_address = _guarded(
                result, "reading a code reference",
                lambda: (getattr(ref, "function", None), _int(getattr(ref, "address", None))), (None, None))
            if function is None or ref_address is None:
                continue
            calls = _guarded(result, "reading the IL of a code reference",
                             lambda: [call for instruction in _mlil_at(function, ref_address, result)
                                      for call in _calls_in(instruction, losses=result)], [])
            for call in calls:
                kind = _guarded(result, "reading a call instruction",
                                lambda: _classify_call(call, target, function, result.is_thunk), None)
                if kind is None:
                    continue
                matched += 1
                tail, jump, start = kind
                if tail:
                    if start in visited_thunks or start in targets:
                        continue  # its callers are (or will be) scanned already
                    if thunk_depth < MAX_THUNK_DEPTH:
                        # A jump thunk to the API: calls of the thunk are calls of the API.
                        visited_thunks.add(start)
                        passes = _forwarded(call)
                        if forwarded is not None:
                            passes = forwarded if passes is None else min(passes, forwarded)
                        queue.append((start, api, thunk_depth + 1, (function, call, ref_address, forwarded), passes))
                        continue
                    result.cap(f"the jump thunk at {start:#x} is more than {MAX_THUNK_DEPTH} thunks away from "
                               f"{api}; its callers were not followed and its own call is reported instead")
                if jump:
                    # An indirect jump inside a larger function: not recorded as a call (it carries no arguments),
                    # but it may be a tail jump Binary Ninja did not lift as a tail call, so it is never dropped
                    # without a word (see the warning below).
                    jumps.append((api, _guarded(result, "reading the address of a jump",
                                                lambda: _int(getattr(call, "address", None)), None) or ref_address))
                    continue
                result.add(api, function, call, ref_address, forwarded)
        if refs.stopped:
            _report_jumps(result, jumps)
            return result
        if fallback is not None and not matched:
            # The thunk has no caller in code (it is only referenced by data, e.g. DriverUnload): keep its call.
            result.add(api, *fallback)
    _report_jumps(result, jumps)
    return result


def _report_jumps(result: _Collector, jumps: List[Tuple[str, int]]) -> None:
    """Warn about the indirect jumps to a table API that were not recorded as calls (the inventory is partial)."""
    unique = list(dict.fromkeys(jumps))
    if not unique:
        return
    shown = ", ".join(f"{api} at {address:#x}" for api, address in unique[:4]) + (", ..." if len(unique) > 4 else "")
    result.cap(f"{at_least(len(unique), 'indirect jumps')} to registration APIs inside functions that are not jump "
               f"thunks were not recorded as calls ({shown}); such a jump may be a tail call Binary Ninja did not lift "
               "as one, so a registration or unregistration may be missing from the inventory")


# image access for the core


class _Tally(Losses):
    """The losses of one :func:`runtime_stores` call: each is forwarded to the scan's ``parent`` and kept.

    The kept messages travel back to the core as a :class:`~.core.memory.StoreLoss`, so a
    lost run-time store is reported against the call site whose structure it belongs
    to (and its strings are marked uncertain), not only in the scan's global count.
    """

    def __init__(self, parent: Optional[Losses]) -> None:
        super().__init__()
        self.parent = parent
        self.lost: List[str] = []

    def failed(self, what: str, exc: BaseException) -> None:
        self.lost.append(f"{what} failed ({type(exc).__name__}: {exc})")
        self.partial = True
        if self.parent is not None:
            self.parent.failed(what, exc)
        else:
            log("warn", f"{what} failed ({type(exc).__name__}: {exc}); the results that depend on it are missing")

    def cap(self, message: str) -> None:
        self.lost.append(message)
        self.partial = True
        if self.parent is not None:
            self.parent.cap(message)
        else:
            log("warn", message)

    def capped(self, what: str) -> None:
        """A per-element cap reached while resolving a store (a dominator or call-depth cap): kept and forwarded.

        Like :meth:`failed` and :meth:`cap`, so a value it left unresolved reaches the core
        as a :class:`~.core.memory.StoreLoss` and the scan's "at least N" warnings.
        """
        self.lost.append(what)
        self.partial = True
        if self.parent is not None:
            self.parent.capped(what)
        else:
            log("warn", f"{what}; the results that depend on it may be missing")


def runtime_stores(bv, address: int, length: int, losses: Optional[Losses] = None,
                   cancelled: Cancelled = None) -> List[Any]:
    """``(field address, width, value)`` for each store code makes into ``[address, address + length)``.

    At most :data:`MAX_STORE_REFS` references are loaded and searched; more is reported as a
    cap.  Every failed read and cap is reported through ``losses`` (else the scan in
    progress) and, as a leading :class:`~.core.memory.StoreLoss` entry, to the core, which
    charges it to the registration that reads this structure.  Cancellation is polled
    every :data:`PROGRESS_EVERY` references; a cancel is reported like a cap.
    """
    tally = _Tally(losses if losses is not None else _ACTIVE_LOSSES.get())
    found: List[Any] = []
    with _collecting(tally):
        refs = Bounded(
            _code_refs(bv, address, length, tally, limit=MAX_STORE_REFS), cap=MAX_STORE_REFS, cancelled=cancelled,
            poll_every=PROGRESS_EVERY,
            on_cap=lambda cap: tally.cap(
                f"more than {cap} code references point into the structure at {address:#x}; only the first {cap} "
                f"were searched for run-time stores ({at_least(cap + 1, 'exist')}), so a field may show its static "
                "value"),
            on_cancel=lambda count: tally.cap(
                f"the search for run-time stores into the structure at {address:#x} was cancelled after {count} "
                "code references, so a field may show its static value"))
        for ref in refs:
            function, ref_address = _guarded(
                tally, "reading a code reference",
                lambda: (getattr(ref, "function", None), _int(getattr(ref, "address", None))), (None, None))
            if function is None or ref_address is None:
                continue
            for instruction in _mlil_at(function, ref_address, tally):
                store = _guarded(tally, "reading a run-time store", lambda: _store_into(instruction, address, length),
                                 None)
                if store is not None:
                    found.append(store)
    if tally.lost:
        found.insert(0, StoreLoss("; ".join(dict.fromkeys(tally.lost)), cancelled=refs.was_cancelled))
    return found


def _store_into(instruction: Any, address: int, length: int) -> Optional[Tuple[int, int, ArgValue]]:
    """``(field address, width, value)`` when ``instruction`` stores into ``[address, address + length)``."""
    op = _op(instruction)
    if op not in ("MLIL_STORE", "MLIL_STORE_STRUCT"):
        return None
    dest = _const_address(getattr(instruction, "dest", None))
    if dest is None:
        return None
    if op == "MLIL_STORE_STRUCT":
        dest += _int(getattr(instruction, "offset", 0)) or 0
    width = _int(getattr(instruction, "size", None))
    if width is None or not address <= dest < address + length:
        return None
    return dest, width, arg_value(getattr(instruction, "src", None))


def _pointer_size(bv, losses: Optional[Losses] = None) -> int:
    """The view's (else its architecture's) pointer size; 8 when neither is readable (a failure is reported)."""
    error: Optional[BaseException] = None
    for read in (lambda: bv, lambda: getattr(bv, "arch", None)):
        try:
            size = _int(getattr(read(), "address_size", None))
        except Exception as exc:
            error = error or exc
            continue
        if size in (4, 8):
            return size
    if error is not None:
        _failed(losses, "reading the address size of the view (8 bytes is assumed)", error)
    return 8


def _little_endian(bv, losses: Optional[Losses] = None) -> bool:
    def read() -> bool:
        endianness = getattr(bv, "endianness", None)
        return "Big" not in (getattr(endianness, "name", None) or str(endianness))
    return _guarded(losses, "reading the endianness of the view (little-endian is assumed)", read, True)


def _writable(bv, losses: Optional[Losses] = None) -> Callable[[int], Optional[bool]]:
    """``writable(address)`` for :class:`Memory`: whether code may write the image memory at ``address``.

    ``None`` (not known) when no segment holds the address or the segment cannot be read
    (the failure is reported); the core then marks the values read there as possibly
    changed at run time.
    """
    def writable(address: int) -> Optional[bool]:
        segment = _guarded(losses, "reading the segment of a decoded structure", lambda: bv.get_segment_at(address),
                           None)
        if segment is None:
            return None
        answer = _guarded(losses, "reading whether a segment is writable", lambda: segment.writable, None)
        return answer if isinstance(answer, bool) else None
    return writable


def _reader(bv) -> Callable[[int, int], bytes]:
    def read(address: int, length: int) -> bytes:
        return bv.read(address, length)
    return read


def _symbol_namer(bv, losses: Optional[Losses] = None) -> Callable[[int], Optional[str]]:
    def name(address: int) -> Optional[str]:
        try:
            symbol = bv.get_symbol_at(address)
        except Exception as exc:
            _failed(losses, "reading a symbol name", exc)
            return None
        return _symbol_name(symbol) if symbol is not None else None
    return name


def _current_name(bv, address: int) -> Optional[str]:
    """The current name at ``address`` (``None``: no name at all); any failed read raises.

    Strict on purpose: whether a callback function may be renamed and retyped depends on
    this name, so a read that fails must never look like "no name" (a default name).
    """
    function = bv.get_function_at(address)
    if function is not None:
        symbol = function.symbol
        found = _first_name(symbol, ("name", "raw_name"), strict=True) if symbol is not None else ""
        found = found or _first_name(function, ("name",), strict=True)
        if not found:  # every function has a name (``sub_...`` at least): none means the read did not work
            raise ValueError(f"the function at {address:#x} gave no name")
        return found
    symbol = bv.get_symbol_at(address)
    return (_first_name(symbol, ("raw_name", "name"), strict=True) or None) if symbol is not None else None


def _name_of_function(bv, losses: Optional[Losses] = None) -> Callable[[int], Optional[str]]:
    """``name(address)`` for :func:`plan_functions`: :data:`UNREADABLE_NAME` when any read of the name fails.

    The unreadable marker is not a default name, so such a function is neither renamed
    nor retyped; the failure is reported through ``losses``.
    """
    def name(address: int) -> Optional[str]:
        try:
            return _current_name(bv, address)
        except Exception as exc:
            _failed(losses, "reading the name of a callback function", exc)
            return UNREADABLE_NAME
    return name


#: How call sites were lost when the scan for them lost data (see :func:`_analyze_collected`).
SITES_LOST_TEXT = ("the search for call sites lost data (a failed read, a cap or a cancel; see the warnings), so call "
                   "sites may be missing")


@dataclass
class ScanResult:
    inventory: Inventory
    plans: List[FunctionPlan]
    sites: int = 0


def scan(bv, *, progress: Progress = None, cancelled: Cancelled = None) -> ScanResult:
    """Find the call sites, analyse them and plan the callback functions."""
    collected = collect_sites(bv, progress=progress, cancelled=cancelled)
    with _collecting(collected):
        return _analyze_collected(bv, collected, progress, cancelled)


def _analyze_collected(bv, collected: _Collector, progress: Progress, cancelled: Cancelled) -> ScanResult:
    if progress is not None:
        progress(f"Decoding {len(collected.sites)} call sites")
    memory = Memory(_reader(bv), pointer_size=_pointer_size(bv, collected), little=_little_endian(bv, collected),
                    stores=lambda address, length: runtime_stores(bv, address, length, collected, cancelled),
                    writable=_writable(bv, collected))
    # Whether the search for call sites lost data, taken before the analysis (whose run-time store reads also report to
    # ``collected`` but never drop a site): the core then finds no registration UNPAIRED (one may have been missed).
    lost = SITES_LOST_TEXT if collected.partial else None
    inventory = analyze(collected.sites, memory, _symbol_namer(bv, collected), cancelled, sites_lost=lost)
    for warning in inventory.warnings:  # the core's own losses and caps (the adapter's are logged already)
        log("warn", warning)
    # One name read per callback function: capped and polled like every other pass (no read after a cancel).
    planning: List[str] = []
    plans = plan_functions(inventory, _name_of_function(bv, collected), cancelled=cancelled, problems=planning,
                           given=_given_names(bv))
    for problem in planning:
        log("warn", problem)
        inventory.warnings.append(problem)
        inventory.partial = True
    inventory.warnings[:0] = collected.finish()
    if collected.partial:
        inventory.partial = True
    return ScanResult(inventory, plans, len(collected.sites))


# results -> view


@dataclass(frozen=True)
class ApplyOptions:
    create_functions: bool = True
    rename: bool = True
    prototypes: bool = True
    annotate: bool = True


@dataclass
class ApplyResult:
    created: int = 0
    renamed: int = 0
    typed: int = 0
    comments: int = 0
    tags: int = 0
    names: List[Tuple[int, str]] = field(default_factory=list)
    #: The addresses of the functions that received a prototype.
    typed_at: List[int] = field(default_factory=list)
    comment_sites: List[int] = field(default_factory=list)
    tag_sites: List[Tuple[int, int]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    #: True when the caller cancelled before every function and site was processed.
    cancelled: bool = False


@contextlib.contextmanager
def _undo_group(bv, warnings: Optional[List[str]] = None) -> Iterator[None]:
    """Group the edits made inside the block into one undo action when the view supports it.

    Opening a group never aborts the edits: when ``undoable_transaction`` fails to open,
    ``begin_undo_actions``/``commit_undo_actions`` are tried, and when those fail too the
    edits run without a group.  Each failure is logged at warn level and added to
    ``warnings``.  An exception raised by the edits themselves is never swallowed.
    """
    def failed(what: str, exc: BaseException) -> None:
        message = f"{what} failed ({type(exc).__name__}: {exc}); the edits may not form one undo step"
        log("warn", message)
        if warnings is not None:
            warnings.append(message)

    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        stack = contextlib.ExitStack()
        try:
            stack.enter_context(transaction())
        except Exception as exc:
            failed("opening an undo transaction", exc)
        else:
            try:
                yield
            except BaseException as error:
                # The edits' own exception propagates; a failing close of the transaction is only reported.
                try:
                    stack.__exit__(type(error), error, error.__traceback__)
                except Exception as exc:
                    if exc is not error:
                        failed("closing an undo transaction", exc)
                raise
            try:
                stack.close()
            except Exception as exc:  # the edits are made: a failed commit never loses their records or the report
                failed("committing an undo transaction", exc)
            return
    begin = getattr(bv, "begin_undo_actions", None)
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(begin) and callable(commit):
        try:
            state = begin()
        except Exception as exc:
            failed("beginning an undo group", exc)
        else:
            try:
                yield
            finally:
                try:
                    commit(state)
                except Exception as exc:
                    failed("committing an undo group", exc)
            return
    yield


def strip_comment(text: Optional[str]) -> str:
    """``text`` without its ``[kcb]`` lines."""
    if not text:
        return ""
    return "\n".join(line for line in text.split("\n") if not line.startswith(COMMENT_PREFIX))


def merge_comment(existing: Optional[str], line: str) -> str:
    kept = strip_comment(existing)
    return f"{kept}\n{line}" if kept else line


def _not_executable(bv, address: int, problems: Problems) -> Optional[str]:
    """Why no function may be created at ``address``: ``None`` when it is in an executable segment.

    ``""`` when the segment cannot be read (recorded in ``problems`` with its own message,
    never mistaken for a data segment); otherwise the reason to report.
    """
    executable = _guarded(problems, lambda exc: f"the segment at {address:#x} could not be read "
                          f"({type(exc).__name__}: {exc}); no function created",
                          lambda: _segment_executable(bv, address), _FAILED)
    if executable is _FAILED:
        return ""
    return None if executable else f"{address:#x} is not in an executable segment; no function created"


def _segment_executable(bv, address: int) -> bool:
    segment = bv.get_segment_at(address)
    return segment is not None and bool(segment.executable)


def _platform(bv, problems: Optional[Problems] = None) -> Any:
    return _guarded(problems or Problems(), lambda exc: f"reading the platform of the view failed "
                    f"({type(exc).__name__}: {exc}); the view's default is used", lambda: getattr(bv, "platform", None),
                    None)


def _calling_convention(bv, problems: Optional[Problems] = None) -> str:
    platform = _platform(bv, problems)
    name = _guarded(problems or Problems(), lambda exc: f"reading the platform name failed ({type(exc).__name__}: "
                    f"{exc}); the default calling convention is used",
                    lambda: str(getattr(platform, "name", "") or ""), "")
    return "__stdcall" if name in ("windows-x86", "windows-kernel-x86") else ""


def _apply_type(bv, function: Any, plan: FunctionPlan, name: str, result: ApplyResult,
                problems: Optional[Problems] = None) -> None:
    if plan.prototype_role is None:
        return
    sink = problems if problems is not None else Problems(result.warnings)
    has_user_type = _guarded(sink, lambda exc: f"could not check whether the function at {plan.address:#x} has a "
                             f"user type ({type(exc).__name__}: {exc}); no prototype applied",
                             lambda: bool(getattr(function, "has_user_type", False)), _FAILED)
    if has_user_type is _FAILED or has_user_type:  # unknown: a user type may exist, so none is applied
        return
    convention = _calling_convention(bv, sink)
    errors = []
    for typed in (True, False):
        text = prototype(plan.prototype_role, name, typed=typed, calling_convention=convention)
        try:
            parsed, _name = bv.parse_type_string(text)
            function.set_user_type(parsed)
        except Exception as exc:  # unknown WDK types: try the built-in fallback next (reported below if both fail)
            errors.append(f"{text}: {exc}")
            continue
        result.typed += 1
        result.typed_at.append(plan.address)
        return
    sink.note(f"could not apply a prototype at {plan.address:#x}: {'; '.join(errors)}")


def _function_at(bv, address: int, problems: Optional[Problems] = None) -> Any:
    """The function that starts at ``address``, ``None`` when there is none, :data:`_FAILED` when the read failed.

    Without ``problems`` a failed read is ``None`` and logged at warn level.
    """
    if problems is None:
        return _guarded(Problems(), f"reading the function at {address:#x}", lambda: bv.get_function_at(address),
                        None)
    return _guarded(problems, f"reading the function at {address:#x}", lambda: bv.get_function_at(address), _FAILED)


def _containing_function(bv, address: int, start: Optional[int], problems: Optional[Problems] = None) -> Any:
    sink = problems if problems is not None else Problems()
    if start is not None:
        found = _function_at(bv, start, sink)
        if found is not None and found is not _FAILED:
            return found
    functions = _guarded(sink, f"reading the functions that contain {address:#x}",
                         lambda: list(bv.get_functions_containing(address) or ()), [])
    return functions[0] if functions else None


def _ensure_tag_type(bv, problems: Optional[Problems] = None) -> bool:
    def make() -> bool:
        if bv.get_tag_type(TAG_TYPE) is None:
            bv.create_tag_type(TAG_TYPE, TAG_ICON)
        return True
    return _guarded(problems or Problems(), lambda exc: f"could not create the {TAG_TYPE!r} tag type: {exc}; no call "
                    "site is tagged", make, False)


def _site_comments(inventory: Inventory) -> Dict[int, Tuple[Optional[int], List[str]]]:
    lines: Dict[int, Tuple[Optional[int], List[str]]] = {}
    for reg in inventory.registrations:
        count = len(reg.callbacks)
        # A callback that is not a plain fact (see is_fact: a run-time or writable source, or an uncertain one) is
        # counted as only possible, so the comment never states it as registered.
        possible = sum(not is_fact(callback) for callback in reg.callbacks)
        text = (f"{COMMENT_PREFIX} {reg.site.api}: registers {count} callback{'s' if count != 1 else ''}"
                f"{f' ({possible} of them only possible)' if possible else ''}; pairing {reg.status}")
        if reg.unresolved:
            text += f"; {len(reg.unresolved)} unresolved"
        lines.setdefault(reg.site.address, (reg.site.function_start, []))[1].append(text)
    for unreg in inventory.unregistrations:
        state = _MATCH_COMMENT[match_state(unreg)]
        text = f"{COMMENT_PREFIX} {unreg.site.api}: unregisters ({unreg.group}); {state}"
        lines.setdefault(unreg.site.address, (unreg.site.function_start, []))[1].append(text)
    return lines


def apply_results(bv, scan_result: ScanResult, options: ApplyOptions, *, cancelled: Cancelled = None) -> ApplyResult:
    """Create, rename and type callback functions and annotate the sites, as one undo step.

    Every access of the view goes through :func:`_guarded` with this apply's
    :class:`Problems`: a failure skips that one function or site, is a warning in
    ``ApplyResult.warnings`` and is logged at warn level; the apply always completes.
    """
    result = ApplyResult()
    problems = Problems(result.warnings)
    _state, failure = _read_state(bv)
    if failure is not None:
        # Every edit is recorded in the stored state so that Remove Annotations can undo it; a state that cannot be
        # read is never replaced, so this scan's edits could not be recorded: none is made (checked BEFORE editing).
        problems.note(f"{UNREADABLE_STATE} ({failure}); no function was created, renamed or typed and no call site "
                      "was annotated, because these edits could not be recorded for 'Remove Annotations'")
        _record_outcomes(scan_result.plans, result)
        return result
    platform = _platform(bv, problems)
    plans = scan_result.plans
    with _undo_group(bv, result.warnings):
        loop = Bounded(
            plans, cap=MAX_APPLY, cancelled=cancelled, poll_every=1,
            on_cap=lambda cap: problems.note(f"only the first {cap} callback functions were processed; "
                                             f"{at_least(len(plans) - cap, 'callback functions')} were not"),
            on_cancel=lambda count: problems.note(
                f"applying was cancelled; {at_least(len(plans) - count, 'callback functions')} were not processed"))
        for plan in loop:
            _apply_plan(bv, plan, options, platform, result, problems)
        result.cancelled = loop.was_cancelled
        if options.annotate and not result.cancelled:
            _annotate(bv, scan_result.inventory, result, cancelled, problems)
        elif options.annotate:
            problems.note("applying was cancelled; no call site was annotated")
    _record_outcomes(plans, result)
    return result


def _record_outcomes(plans: List[FunctionPlan], result: ApplyResult) -> None:
    """Write what the view actually received back into ``plans``; the single place the report learns it.

    The report and the JSON export name a function and say "renamed" or "typed" from the
    plans (see ``naming.shown_name``), so every plan records the outcome of this apply:
    a rename or prototype that was off, refused, failed or cancelled is ``False``, never the
    planned value.
    """
    renamed = set(result.names)
    typed = set(result.typed_at)
    for plan in plans:
        plan.renamed = (plan.address, plan.new_name) in renamed if plan.new_name else False
        plan.typed = plan.address in typed


def _apply_plan(bv, plan: FunctionPlan, options: ApplyOptions, platform: Any, result: ApplyResult,
                problems: Problems) -> None:
    """Create, rename and type the function of one plan; any failure skips the rest of this plan only.

    A plan that is not ``confirmed`` (only a possible callback, see ``naming``) changes nothing in the view.
    """
    if not plan.confirmed:
        return
    function = _function_at(bv, plan.address, problems)
    if function is _FAILED:
        problems.note(f"the function at {plan.address:#x} could not be read; it was not created, renamed or typed")
        return
    if function is None and options.create_functions:
        refused = _not_executable(bv, plan.address, problems)
        if refused is not None:
            if refused:
                problems.note(refused)
            return
        function = _guarded(problems, lambda exc: f"could not create a function at {plan.address:#x}: {exc}",
                            lambda: bv.create_user_function(plan.address, platform), _FAILED)
        if function is _FAILED:
            return
        if function is None:
            function = _function_at(bv, plan.address, problems)
        if function is None or function is _FAILED:
            problems.note(f"no function exists at {plan.address:#x} after creating one; it was not renamed or typed")
            return
        result.created += 1
    if function is None:
        return
    name = plan.current_name
    if (options.rename and plan.new_name) or (options.prototypes and plan.default_named):
        # The plan read the name during the background scan: a user may have renamed the function since.  The name is
        # read again here, and a name that is no longer the planned one (or that cannot be read) is never replaced.
        current = _guarded(problems, lambda exc: f"could not read the current name at {plan.address:#x} "
                           f"({type(exc).__name__}: {exc}); it was not renamed or typed",
                           lambda: _current_name(bv, plan.address), _FAILED)
        if current is _FAILED:
            return
        # Only the name the plan judged replaceable counts as one this plugin gave (a user-given name in its pattern
        # is never replaced): any other current name is replaceable only when it is none or sub_<hex>.
        given = [(plan.address, plan.current_name)] if plan.default_named and plan.current_name else []
        if not is_default_name(current, plan.address, given):
            problems.note(f"the function at {plan.address:#x} was renamed to {current} after the scan read its name "
                          f"({plan.current_name or 'none'}); it was not renamed or typed")
            return
    if options.rename and plan.new_name:
        def rename() -> bool:
            bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, plan.address, plan.new_name))
            return True
        if _guarded(problems, lambda exc: f"could not rename {plan.address:#x}: {exc}", rename, False):
            result.renamed += 1
            result.names.append((plan.address, plan.new_name))
            name = plan.new_name
    if options.prototypes and plan.default_named:
        _apply_type(bv, function, plan, name or f"sub_{plan.address:x}", result, problems)


def _annotate(bv, inventory: Inventory, result: ApplyResult, cancelled: Cancelled = None,
              problems: Optional[Problems] = None) -> None:
    sink = problems if problems is not None else Problems(result.warnings)
    tags = _ensure_tag_type(bv, sink)
    sites = sorted(_site_comments(inventory).items())

    def stop(count: int) -> None:
        result.cancelled = True
        sink.note(f"annotating was cancelled; {at_least(len(sites) - count, 'call sites')} were not annotated")

    loop = Bounded(sites, cap=MAX_APPLY, cancelled=cancelled, poll_every=1, on_cancel=stop,
                   on_cap=lambda cap: sink.note(f"only the first {cap} call sites were annotated; "
                                                f"{at_least(len(sites) - cap, 'call sites')} were not"))
    for address, (start, lines) in loop:
        _annotate_site(bv, address, start, lines, tags, result, sink)


def _annotate_site(bv, address: int, start: Optional[int], lines: List[str], tags: bool, result: ApplyResult,
                   problems: Problems) -> None:
    """Comment and tag one site; a failure skips that comment or tag only."""
    function = _containing_function(bv, address, start, problems)
    owner = function if function is not None else bv

    def comment() -> bool:
        existing = owner.get_comment_at(address) or ""
        merged = merge_comment(existing, "\n".join(lines))
        if merged != existing:
            owner.set_comment_at(address, merged)
            result.comments += 1
        result.comment_sites.append(address)
        return any(line.startswith(COMMENT_PREFIX) for line in existing.split("\n"))

    # ``None``: the comment could not be read, so whether the plugin annotated the site before is not known.
    annotated_before = _guarded(problems, lambda exc: f"could not comment {address:#x}: {exc}", comment, None)
    if function is not None and annotated_before is not None:
        # An earlier scan commented the site on the view (no function contained it then): its stale line goes, so the
        # site carries one current line.  Only the plugin's own lines are removed; a failure costs this cleanup only.
        def stale() -> None:
            existing = bv.get_comment_at(address) or ""
            if COMMENT_PREFIX in existing:
                bv.set_comment_at(address, strip_comment(existing))
        _guarded(problems, lambda exc: f"could not remove the earlier view comment at {address:#x}: {exc}", stale, None)
    if not (tags and function is not None):
        return

    def tag() -> None:
        # The record that lets Remove Annotations find the tag is read BEFORE the tag is added: a tag whose function
        # start cannot be read is never added, so no tag exists that the stored state does not know.
        owner = _int(getattr(function, "start", None))
        if owner is None:
            raise ValueError("the start of its function could not be read, so the tag could not be removed later; "
                             "no tag was added")
        if annotated_before is not False and not _remove_own_tags(function, address):
            # The plugin tagged this site in an earlier scan (its comment line is there, or the comment could not be
            # read): its own tag is replaced.  When the tags there cannot be listed, a second tag is better than
            # deleting a hand-made one, and the warning says so.
            problems.note(f"the earlier tags at {address:#x} could not be listed; the plugin's earlier tag there may "
                          "remain beside the new one")
        function.add_tag(TAG_TYPE, "; ".join(line[len(COMMENT_PREFIX) + 1:] for line in lines), address)
        result.tags += 1
        result.tag_sites.append((owner, address))

    _guarded(problems, lambda exc: f"could not tag {address:#x}: {exc}", tag, None)


def remove_annotations(bv, *, cancelled: Cancelled = None,
                       problems: Optional[List[str]] = None) -> Tuple[int, int, int]:
    """Remove the plugin's comment lines, tags and names it gave; returns (comments, tags, names).

    A cancel stops every step at once.  The stored state then keeps each site, tag and
    name that was not processed or could not be removed, so a later run removes the rest
    (function comments are not listed by ``bv.address_comments``, only the state knows them).
    Every access of the view goes through :func:`_guarded`: a failure keeps that one
    record for a later run, is logged at warn level and is added to ``problems``.
    """
    sink = Problems(problems)
    state, failure = _read_state(bv)
    if failure is not None:
        sink.note(f"could not read the stored state ({failure}); the comments, tags and names it records are not "
                  "removed")
    counts = [0, 0, 0]
    keep_sites: List[int] = []
    keep_tags: List[List[Any]] = []
    keep_names: List[List[Any]] = []
    stop = _Stop(cancelled)
    with _undo_group(bv, sink.warnings):
        sites = {_int(a) for a in _list(state.get("comment_sites"))}
        sites |= _guarded(sink, "listing the view's comments (only the recorded sites are cleaned)",
                          lambda: _commented_sites(bv, stop, sink), set())
        ordered = sorted(a for a in sites if a is not None)
        loop = _remove_loop(ordered, stop, sink, "comment sites")
        for address in loop:
            if not _clear_comment(bv, address, sink, counts):
                keep_sites.append(address)
        keep_sites += ordered[loop.count:]
        pairs = _pairs(state.get("tag_sites"))
        loop = _remove_loop(pairs, stop, sink, "tag sites")
        for start, address in loop:
            if not _remove_tag(bv, start, address, sink, counts):
                keep_tags.append([start, address])
        keep_tags += pairs[loop.count:]
        named = _pairs(state.get("names"), named=True)
        loop = _remove_loop(named, stop, sink, "names")
        for address, name in loop:
            if not _remove_name(bv, address, name, sink, counts):
                keep_names.append([address, name])
        keep_names += named[loop.count:]
    if stop.hit:
        log("warn", f"removing annotations was cancelled; {len(keep_sites)} comment sites, {len(keep_tags)} tag "
            f"sites and {len(keep_names)} names are kept for a later run")
    if state:
        state = dict(state)
        state["comment_sites"], state["tag_sites"], state["names"] = keep_sites, keep_tags, keep_names
        _store(bv, state)
    return counts[0], counts[1], counts[2]


def _commented_sites(bv, stop: "_Stop", problems: Problems) -> Set[int]:
    """The addresses whose view comment carries the plugin's prefix, through the single bounded, polled loop.

    At most :data:`MAX_COMMENT_SCAN` comments are looked at (more is an "at least N"
    problem: the recorded sites are still cleaned) and cancellation is polled every
    :data:`PROGRESS_EVERY` comments.
    """
    comments = getattr(bv, "address_comments", None) or {}
    items = comments.items() if hasattr(comments, "items") else dict(comments).items()
    loop = Bounded(items, cap=MAX_COMMENT_SCAN, cancelled=stop, poll_every=PROGRESS_EVERY,
                   on_cap=lambda cap: problems.note(
                       f"only the first {cap} comments of the view were searched for {COMMENT_PREFIX} lines "
                       f"({at_least(cap + 1, 'comments')} exist); the recorded sites are still cleaned"),
                   on_cancel=lambda count: problems.note(
                       f"listing the view's comments was cancelled after {count} comments; only the recorded "
                       "sites are cleaned"))
    return {address for address, text in loop if COMMENT_PREFIX in (text or "")}


def _remove_loop(items: List[Any], stop: "_Stop", problems: Problems, noun: str) -> "Bounded[Any]":
    """The bounded, cancellable loop of one removal step; the records not reached stay in the state."""
    return Bounded(items, cap=MAX_APPLY, cancelled=stop, poll_every=1,
                   on_cap=lambda cap: problems.note(f"only the first {cap} recorded {noun} were processed; "
                                                    f"{at_least(len(items) - cap, noun)} are kept for a later run"))


def _clear_comment(bv, address: int, problems: Problems, counts: List[int]) -> bool:
    """Strip the plugin's lines at ``address`` in the view and every function there; ``False``: one failed."""
    owners = _guarded(problems, f"reading the functions that contain {address:#x}",
                      lambda: list(bv.get_functions_containing(address) or ()), _FAILED)
    cleared = owners is not _FAILED
    for owner in [bv] + (owners if owners is not _FAILED else []):
        def clear() -> bool:
            text = owner.get_comment_at(address) or ""
            if COMMENT_PREFIX in text:
                owner.set_comment_at(address, strip_comment(text))
                counts[0] += 1
            return True
        cleared = _guarded(problems, lambda exc: f"could not clear the comment at {address:#x}: {exc}", clear,
                           False) and cleared
    return cleared


def _remove_tag(bv, start: int, address: int, problems: Problems, counts: List[int]) -> bool:
    """Remove the plugin's tag at ``address``; ``False`` when it could not be (the record is kept)."""
    function = _function_at(bv, start, problems)
    if function is _FAILED:
        return False
    if function is None:
        return True  # the function is gone, and its tags with it

    def remove() -> bool:
        if not _remove_own_tags(function, address):
            raise RuntimeError("the tags at the address could not be listed")
        counts[1] += 1
        return True
    return _guarded(problems, lambda exc: f"could not remove the tag at {address:#x}: {exc}", remove, False)


def _is_own_tag(tag: Any) -> bool:
    """Whether ``tag`` is one the plugin added: of :data:`TAG_TYPE` and with data the plugin writes (:data:`OWN_TAG`)."""
    kind = getattr(tag, "type", None)
    return getattr(kind, "name", kind) == TAG_TYPE and bool(OWN_TAG.fullmatch(str(getattr(tag, "data", "") or "")))


def _remove_own_tags(function: Any, address: int) -> bool:
    """Remove only the plugin's own tags at ``address``; the single place a tag is removed.

    A ``Kernel Callback`` tag a user added there by hand (any other data) is kept.  When
    every tag of the type at ``address`` is the plugin's, one call removes them all;
    otherwise each own tag is removed by itself.  ``False`` when the tags could not be
    listed (nothing is removed then, so no hand-made tag is ever lost to a failed read).
    A failing removal raises (the caller's guard reports it).
    """
    getter = getattr(function, "get_tags_at", None)
    if not callable(getter):
        return False
    try:
        tags = list(getter(address, auto=False) or ())
    except Exception as exc:
        log("warn", f"listing the tags at {address:#x} failed ({type(exc).__name__}: {exc})")
        return False
    typed = [tag for tag in tags if getattr(getattr(tag, "type", None), "name", None) == TAG_TYPE]
    own = [tag for tag in typed if _is_own_tag(tag)]
    if len(own) == len(typed):  # no hand-made tag of the type there: one call removes the plugin's
        function.remove_user_address_tags_of_type(address, TAG_TYPE)
    else:
        for tag in own:
            function.remove_user_address_tag(address, tag)
    return True


def _remove_name(bv, address: int, name: str, problems: Problems, counts: List[int]) -> bool:
    """Remove the name the plugin gave ``address`` if it is still that name; ``False``: not known (kept)."""
    def remove() -> bool:
        symbol = bv.get_symbol_at(address)
        if symbol is None:
            return True
        current = _first_name(symbol, ("raw_name", "name"), strict=True)  # a failed read keeps the record
        if current == name and not getattr(symbol, "auto", False):
            bv.undefine_user_symbol(symbol)
            counts[2] += 1
        return True
    return _guarded(problems, lambda exc: f"could not remove the name at {address:#x}: {exc}", remove, False)


class _Stop:
    """A cancel check that stays true once the caller cancelled."""

    def __init__(self, cancelled: Cancelled) -> None:
        self.cancelled = cancelled
        self.hit = False

    def __call__(self) -> bool:
        if not self.hit and self.cancelled is not None and self.cancelled():
            self.hit = True
        return self.hit


# stored state (view metadata)


def _store(bv, payload: Dict[str, Any]) -> Optional[str]:
    """Store ``payload``; the failure (logged at warn level) or ``None``."""
    store = getattr(bv, "store_metadata", None)
    if not callable(store):
        return None
    try:
        store(METADATA_KEY, payload)
        store(MARKER_KEY, 1)
    except Exception as exc:
        log("warn", f"could not store the report in the view: {exc}")
        return f"{type(exc).__name__}: {exc}"
    return None


def has_stored_state(bv) -> bool:
    """Whether a scan stored its state in ``bv``: reads only the small marker, never the stored report.

    Cheap enough for a menu-validity check, which the UI calls on every menu redraw.
    """
    getter = getattr(bv, "query_metadata", None)
    if not callable(getter):
        return False
    try:
        return bool(getter(MARKER_KEY))
    except Exception as exc:
        if not isinstance(exc, KeyError):  # KeyError: nothing stored; a failure is reported when a command runs
            log("debug", f"could not read the stored-state marker ({type(exc).__name__}: {exc})")
        return False


def store_state(bv, title: str, scan_result: ScanResult, applied: Optional[ApplyResult]) -> Dict[str, Any]:
    """Keep the rendered report, the JSON export and what was annotated in the view's metadata.

    The annotation records of earlier scans are merged in, so 'Remove Annotations' can
    undo them all.  When the stored state exists but cannot be read, it is not replaced
    (replacing it would drop those records): a warning says so and the returned payload
    is not stored.
    """
    previous, failure = _read_state(bv)
    inventory, plans = scan_result.inventory, scan_result.plans
    payload: Dict[str, Any] = {
        "format": METADATA_FORMAT,
        "version": METADATA_VERSION,
        "title": title,
        "markdown": markdown_report(inventory, title, plans),
        "plaintext": plaintext_report(inventory, title, plans),
        "json": json_text(inventory, plans),
        "comment_sites": sorted(set(_list(previous.get("comment_sites")) +
                                    (applied.comment_sites if applied else []))),
        "tag_sites": _unique(_pairs(previous.get("tag_sites")) +
                             ([list(p) for p in applied.tag_sites] if applied else [])),
        "names": _unique(_pairs(previous.get("names"), named=True) +
                         ([list(p) for p in applied.names] if applied else [])),
    }
    if failure is not None:
        log("warn", f"could not read the stored state of earlier scans ({failure}); it is kept unchanged so that "
            "'Remove Annotations' can still undo them, so the report and the annotations of this scan "
            f"({len(payload['comment_sites'])} comment sites, {len(payload['tag_sites'])} tag sites, "
            f"{len(payload['names'])} names) are not recorded")
        return _unrecorded(payload, inventory, title, plans, applied,
                           f"{UNREADABLE_STATE} ({failure}), so it was kept unchanged and this report is not stored")
    stored = _store(bv, payload)
    if stored is not None:
        return _unrecorded(payload, inventory, title, plans, applied,
                           f"the report could not be stored in the view ({stored})")
    return payload


def _unrecorded(payload: Dict[str, Any], inventory: Inventory, title: str, plans: List[FunctionPlan],
                applied: Optional[ApplyResult], why: str) -> Dict[str, Any]:
    """The payload shown when it could not be stored: the reason is a warning IN the report the user sees.

    The single place a lost state record reaches the report (not only the log): it names
    what this scan changed in the view that 'Remove Annotations' therefore cannot undo.
    """
    changed = (len(applied.comment_sites), len(applied.tag_sites), len(applied.names)) if applied else (0, 0, 0)
    if any(changed):
        why += (f"; the annotations of this scan ({changed[0]} comment sites, {changed[1]} tag sites and {changed[2]} "
                "names) are not recorded, so 'Remove Annotations' cannot undo them (Undo can)")
    inventory.warnings.append(why)
    shown = dict(payload)
    shown["markdown"] = markdown_report(inventory, title, plans)
    shown["plaintext"] = plaintext_report(inventory, title, plans)
    shown["json"] = json_text(inventory, plans)
    return shown


def _unique(pairs: List[List[Any]]) -> List[List[Any]]:
    """``pairs`` without repeats, in first-seen order (rescans must not grow the stored state)."""
    return [list(p) for p in dict.fromkeys(tuple(p) for p in pairs)]


def _list(value: Any) -> List[int]:
    return [v for v in (value or []) if _int(v) is not None] if isinstance(value, list) else []


def _given_names(bv) -> Set[Tuple[int, str]]:
    """The ``(address, name)`` pairs earlier scans are recorded to have given; empty when the record is unreadable.

    The single source of "a name this plugin gave" for planning: a name in the plugin's
    own pattern that is not recorded here is a user's, so it is never replaced (a failed
    read of the record replaces none of them).
    """
    state, failure = _read_state(bv)
    if failure is not None:
        log("warn", f"could not read the stored state ({failure}); names in this plugin's own pattern are kept as "
            "they are")
        return set()
    return {(_int(address), name) for address, name in _pairs(state.get("names"), named=True)}


def _pairs(value: Any, named: bool = False) -> List[List[Any]]:
    found = []
    for entry in value if isinstance(value, list) else []:
        if isinstance(entry, list) and len(entry) == 2 and _int(entry[0]) is not None and \
                (isinstance(entry[1], str) if named else _int(entry[1]) is not None):
            found.append([entry[0], entry[1]])
    return found


def _read_state(bv) -> Tuple[Dict[str, Any], Optional[str]]:
    """``(stored payload or {}, failure)``: ``failure`` names a read that failed for a reason other than absence.

    ``query_metadata`` raises ``KeyError`` when nothing is stored (absent, not a
    failure); any other exception means a state may exist that could not be read.
    """
    getter = getattr(bv, "query_metadata", None)
    if not callable(getter):
        return {}, None
    try:
        value = getter(METADATA_KEY)
    except KeyError:
        return {}, None
    except Exception as exc:
        return {}, str(exc) or type(exc).__name__
    if not isinstance(value, dict) or value.get("format") != METADATA_FORMAT or \
            value.get("version") != METADATA_VERSION:
        # A state of another format or version (a newer plugin's, or a damaged one) is present but not readable
        # here: a failure, so it is never replaced (its records of earlier annotations would be lost).
        shown = value.get("format") if isinstance(value, dict) else type(value).__name__
        version = value.get("version") if isinstance(value, dict) else None
        return {}, (f"the stored state has format {shown!r} version {version!r}, which this version "
                    f"({METADATA_FORMAT!r} version {METADATA_VERSION}) does not read")
    return value, None


def stored_state(bv) -> Optional[Dict[str, Any]]:
    """The stored payload, or ``None`` when absent, from another format or unreadable."""
    value, _failure = _read_state(bv)
    return value or None
