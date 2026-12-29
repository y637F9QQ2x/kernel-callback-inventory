"""Markdown, plain-text and JSON renderings of an :class:`~.model.Inventory`."""

from __future__ import annotations

import json
from types import MappingProxyType
from typing import Any, Dict, List, Optional, Sequence

from .api_table import role
from .model import CallbackRef, Inventory, Registration, is_fact, match_state
from .naming import FunctionPlan, shown_name

__all__ = ["JSON_FORMAT", "JSON_VERSION", "json_text", "markdown_report", "plaintext_report", "to_json"]

JSON_FORMAT = "kernel-callback-inventory"
JSON_VERSION = 1

_STATUS_TEXT = MappingProxyType({"paired": "paired", "unpaired": "UNPAIRED", "undetermined": "undetermined"})
#: The "Matched" column for each :func:`~.model.match_state` (a possible match is never shown as "yes").
_MATCH_TEXT = MappingProxyType({"yes": "yes", "possible": "possibly (the registration it names is undetermined)",
                                "no": "no"})


def _cell(value: Any) -> str:
    """``value`` escaped for a Markdown table cell or list item; the single escaper of every Markdown text.

    Every text that may come from the binary (a name, an altitude, a component, a note
    that quotes one) goes through here: backslashes, pipes and backticks are escaped, HTML
    angle brackets become entities and line breaks become spaces, so no such text can end
    a list item, a table row or open an HTML element.
    """
    text = "" if value is None else str(value)
    text = text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "'")
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _one_line(text)


def _one_line(text: str) -> str:
    """``text`` on one line: every line break (``\\r``, ``\\n`` and the Unicode ones) becomes a space."""
    return " ".join(text.splitlines()) if text else text


def _plain(value: Any) -> str:
    """``value`` for the plain-text report: unescaped, on one line."""
    return _one_line("" if value is None else str(value))


class _Format:
    """How one rendering writes cells, table rows and headings (Markdown or plain text)."""

    def __init__(self, plain: bool) -> None:
        self.plain = plain
        self.cell = _plain if plain else _cell

    def heading(self, level: int, text: str) -> str:
        return text if self.plain else f"{'#' * level} {text}"

    def table(self, header: Sequence[str]) -> List[str]:
        if self.plain:
            return ["  ".join(header)]
        return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    def row(self, cells: Sequence[str]) -> str:
        return "  ".join(cells) if self.plain else "| " + " | ".join(cells) + " |"


#: The headline of a partial inventory.  The unpaired count is exact: a registration is UNPAIRED only when no call
#: site was lost (see :func:`~.pairing.pair`), so a lost site never makes it a lower bound.
PARTIAL_TEXT = ("The inventory is partial; every count below is a lower bound, except the unpaired count: no "
                "registration is UNPAIRED when call sites were lost (it is undetermined).")


def _count(inventory: Inventory, number: int) -> str:
    return f"at least {number}" if inventory.partial else str(number)


#: How a callback that is not a plain fact (see :func:`~.model.is_fact`) is marked in the summary table.
POSSIBLE_TEXT = "possible"


def _provenance(callback: CallbackRef) -> str:
    """The single provenance mark of a shown callback: empty for a plain fact, else its source and why it is uncertain.

    Every rendering (table, details, plain text) goes through here, so no callback whose
    value may change at run time, or that may never be registered, reads as a fact.
    """
    if is_fact(callback):
        return ""
    marks = [] if callback.source == "static" else [callback.source]
    if callback.uncertain:
        marks.append(POSSIBLE_TEXT)
    return ", ".join(marks)


def _callback_text(registration: Registration) -> str:
    parts = []
    for callback in registration.callbacks:
        label = role(callback.role).title
        if callback.detail:
            label += f" [{callback.detail}]"
        mark = _provenance(callback)
        if mark:
            label += f" ({mark})"
        parts.append(f"{label} {callback.address:#x}")
    return "; ".join(parts) or "none resolved"


def _value_text(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) or "none"
    return "none" if value is None else str(value)


def _detail_lines(details: Dict[str, Any], cell: Any) -> List[str]:
    lines = []
    for key, value in details.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            lines.append(f"- {cell(key)}:")
            for entry in value:
                lines.append("  - " + ", ".join(f"{cell(k)} {cell(_value_text(v))}" for k, v in entry.items()))
        else:
            lines.append(f"- {cell(key)}: {cell(_value_text(value))}")
    return lines


def markdown_report(inventory: Inventory, title: str, functions: Optional[Sequence[FunctionPlan]] = None) -> str:
    return _render(inventory, title, functions, _Format(plain=False))


def _render(inventory: Inventory, title: str, functions: Optional[Sequence[FunctionPlan]], fmt: _Format) -> str:
    cell = fmt.cell
    regs = inventory.registrations
    unpaired = inventory.unpaired()
    lines = [fmt.heading(1, title), ""]
    if inventory.partial:
        lines += [(PARTIAL_TEXT if fmt.plain else f"**{PARTIAL_TEXT}**"), ""]
    lines.append(f"{_count(inventory, len(regs))} registrations, {_count(inventory, len(inventory.callbacks()))} "
                 f"callbacks, {_count(inventory, len(inventory.unregistrations))} unregistrations, "
                 f"{len(unpaired)} unpaired registrations.")
    lines.append("")
    if inventory.empty:
        lines += ["No callback registration or unregistration call was found.", ""]
    if regs:
        lines += [fmt.heading(2, "Registrations"), ""] + fmt.table(("API", "Site", "Function", "Pairing", "Callbacks"))
        for reg in regs:
            lines.append(fmt.row((cell(reg.site.api), f"{reg.site.address:#x}", cell(reg.site.function),
                                  _STATUS_TEXT.get(reg.status, reg.status), cell(_callback_text(reg)))))
        lines.append("")
        lines += [fmt.heading(2, "Details"), ""]
        for reg in regs:
            lines.append(fmt.heading(3, cell(f"{reg.site.api} at {reg.site.address:#x}")))
            lines.append("")
            lines.append(f"- Pairing: {_STATUS_TEXT.get(reg.status, reg.status)} ({cell(reg.status_reason)})")
            lines += _detail_lines(reg.details, cell)
            for callback in reg.callbacks:
                detail = f" [{callback.detail}]" if callback.detail else ""
                why = f"; {POSSIBLE_TEXT}: {callback.uncertain}" if callback.uncertain else ""
                lines.append("- Callback: " + cell(f"{role(callback.role).title}{detail} at {callback.address:#x} "
                                                   f"({callback.source}{why})"))
            for text in reg.unresolved:
                lines.append(f"- Unresolved: {cell(text)}")
            for text in reg.notes:
                lines.append(f"- Note: {cell(text)}")
            lines.append("")
    if inventory.unregistrations:
        lines += [fmt.heading(2, "Unregistrations"), ""] + fmt.table(("API", "Site", "Function", "Identity",
                                                                       "Matched"))
        for unreg in inventory.unregistrations:
            identity = "unresolved" if unreg.identity is None else _identity_text(unreg.identity)
            if unreg.uncertain:
                identity += f" (uncertain: {unreg.uncertain})"
            lines.append(fmt.row((cell(unreg.site.api), f"{unreg.site.address:#x}", cell(unreg.site.function),
                                  cell(identity), _MATCH_TEXT[match_state(unreg)])))
        lines.append("")
    if inventory.callback_objects:
        lines += [fmt.heading(2, "Callback objects (ExCreateCallback)"), ""]
        for record in inventory.callback_objects:
            name = record.get("name") or "name not resolved"
            if record.get("guessed"):
                name += " (guessed from a \\Callback\\ string in the same function)"
            slot = record.get("slot")
            lines.append(f"- {record['site']:#x}: {cell(name)}, object stored at "
                         f"{'unresolved' if slot is None else f'{slot:#x}'}")
            for note in record.get("notes") or ():
                lines.append(f"  - Note: {cell(note)}")
        lines.append("")
    if functions:
        lines += [fmt.heading(2, "Callback functions"), ""] + fmt.table(("Address", "Roles", "Name", "Note"))
        for plan in functions:
            name, outcome = shown_name(plan)
            notes = list(plan.notes) + ([outcome] if outcome else [])
            lines.append(fmt.row((f"{plan.address:#x}", cell(", ".join(plan.roles)), cell(name or ""),
                                  cell("; ".join(notes)))))
        lines.append("")
    if inventory.warnings:
        lines += [fmt.heading(2, "Warnings"), ""] + [f"- {cell(text)}" for text in inventory.warnings] + [""]
    return "\n".join(lines)


def _identity_text(identity: Any) -> str:
    kind, value = identity
    if kind == "load":
        return f"handle in [{value:#x}]"
    if kind == "const":
        return f"{value:#x}"
    return str(value)


def plaintext_report(inventory: Inventory, title: str, functions: Optional[Sequence[FunctionPlan]] = None) -> str:
    """The report without Markdown syntax: no table rules, heading marks or escaping."""
    return _render(inventory, title, functions, _Format(plain=True))


def _registration_json(reg: Registration) -> Dict[str, Any]:
    return {
        "api": reg.site.api,
        "site": reg.site.address,
        "function": reg.site.function,
        "group": reg.group,
        "pairing": reg.status,
        "pairing_reason": reg.status_reason,
        "callbacks": [_callback_json(cb) for cb in reg.callbacks],
        "details": reg.details,
        "unresolved": list(reg.unresolved),
        "notes": list(reg.notes),
    }


def _callback_json(callback: CallbackRef) -> Dict[str, Any]:
    """One callback; ``uncertain`` (why it may never be registered) is present only for a possible callback."""
    record: Dict[str, Any] = {"role": callback.role, "address": callback.address, "detail": callback.detail,
                              "source": callback.source}
    if callback.uncertain:
        record["uncertain"] = callback.uncertain
    return record


def _function_json(plan: FunctionPlan) -> Dict[str, Any]:
    """One callback function: ``renamed`` and ``typed`` say only what the view received (see :func:`shown_name`).

    ``planned_name`` is the name the plan chose (``None``: none); ``applied`` is False for a
    plan that was never applied to the view (``renamed`` and ``typed`` are then False too).
    """
    name, outcome = shown_name(plan)
    return {"address": plan.address, "roles": list(plan.roles), "name": name, "planned_name": plan.new_name,
            "renamed": plan.renamed is True, "prototype_role": plan.prototype_role, "typed": plan.typed is True,
            "applied": plan.renamed is not None or plan.typed is not None,
            "notes": list(plan.notes) + ([outcome] if outcome else [])}


def to_json(inventory: Inventory, functions: Optional[Sequence[FunctionPlan]] = None) -> Dict[str, Any]:
    """A JSON-serialisable dictionary of the inventory."""
    return {
        "format": JSON_FORMAT,
        "version": JSON_VERSION,
        "partial": inventory.partial,
        "registrations": [_registration_json(reg) for reg in inventory.registrations],
        "unregistrations": [{"api": u.site.api, "site": u.site.address, "function": u.site.function,
                             "group": u.group, "identity": None if u.identity is None else list(u.identity),
                             "matched": u.matched, "match": match_state(u), "notes": list(u.notes),
                             **({"uncertain": u.uncertain} if u.uncertain else {})} for u in inventory.unregistrations],
        "callback_objects": [dict(record, notes=list(record.get("notes") or ())) for record in inventory.callback_objects],
        "functions": [_function_json(p) for p in (functions or ())],
        "warnings": list(inventory.warnings),
    }


def json_text(inventory: Inventory, functions: Optional[Sequence[FunctionPlan]] = None) -> str:
    return json.dumps(to_json(inventory, functions), indent=2, ensure_ascii=False) + "\n"
