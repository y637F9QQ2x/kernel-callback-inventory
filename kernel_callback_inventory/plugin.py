"""Plugin registration (commands, settings) and the background command implementations."""

from __future__ import annotations

import functools
import json
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple

import binaryninja as bn

from . import bn_adapter as adapter

__all__ = ["COMMANDS", "MENU", "SETTINGS", "SETTINGS_GROUP", "Options", "register"]

MENU = "Kernel Callback Inventory"
SETTINGS_GROUP = "kernel_callback_inventory"

_REGISTERED = False
#: The commands a partial registration got in (a failed one is retried by the next :func:`register` call); emptied
#: once every command is registered.
_COMMANDS_DONE: Set[str] = set()
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("createFunctions", {
        "title": "Create functions at callback addresses",
        "type": "boolean",
        "default": True,
        "description": "Create a function at each resolved callback address in an executable segment that has none.",
    }),
    ("renameCallbacks", {
        "title": "Rename default-named callbacks",
        "type": "boolean",
        "default": True,
        "description": ("Rename callback functions that still have a default name (sub_...) after their role, for "
                        "example ProcessNotify_1400012A0. Named functions are never renamed."),
    }),
    ("applyPrototypes", {
        "title": "Apply WDK prototypes",
        "type": "boolean",
        "default": True,
        "description": ("Give default-named callback functions without a user type the WDK prototype of their role "
                        "(falling back to built-in C types when the WDK types are not available)."),
    }),
    ("annotateSites", {
        "title": "Comment and tag registration sites",
        "type": "boolean",
        "default": True,
        "description": "Write a comment and a 'Kernel Callback' tag at each registration and unregistration site.",
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Open the Markdown report when a scan finishes.",
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    create_functions: bool = True
    rename: bool = True
    prototypes: bool = True
    annotate: bool = True
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read(name: str) -> bool:
            try:
                if not settings.contains(_key(name)):
                    return bool(_DEFAULTS[name])
                return bool(settings.get_bool(_key(name), bv))
            except Exception:  # API differences: fall back to the default
                return bool(_DEFAULTS[name])

        return cls(create_functions=read("createFunctions"), rename=read("renameCallbacks"),
                   prototypes=read("applyPrototypes"), annotate=read("annotateSites"), show_report=read("showReport"))

    def apply_options(self) -> adapter.ApplyOptions:
        return adapter.ApplyOptions(create_functions=self.create_functions, rename=self.rename,
                                    prototypes=self.prototypes, annotate=self.annotate)


def _view_name(bv) -> str:
    metadata = getattr(bv, "file", None)
    try:
        shown = str(getattr(metadata, "display_name", "") or "")
    except Exception:
        shown = ""
    raw = shown or str(getattr(metadata, "filename", "") or "")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _title(bv) -> str:
    return f"{MENU}: {_view_name(bv)}"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _launch(bv, task: "_Task") -> Optional["_Task"]:
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        _notify(f"{MENU} is already running on {_view_name(bv)}; wait for it to finish or cancel it in the status "
                "bar.", level="warn")
        return None
    task.guard = key
    try:
        task.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        raise
    return task


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options or Options.from_settings(bv)
        self.guard: Optional[object] = None
        self.completed = False

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


class ScanTask(_Task):
    """Inventory the view's callback registrations, annotate them and report."""

    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "scanning callback registrations", options)
        self.result: Optional[adapter.ScanResult] = None
        self.applied: Optional[adapter.ApplyResult] = None

    def _run(self) -> None:
        self._progress("Finding registration call sites")
        result = adapter.scan(self.bv, progress=self._progress, cancelled=self._cancelled)
        self.result = result
        name = _view_name(self.bv)
        if self._cancelled():
            adapter.log("warn", f"{name}: the scan was cancelled; nothing was changed and the previously stored "
                        "report is kept.")
            return
        self._progress("Applying names, prototypes and annotations")
        self.applied = adapter.apply_results(self.bv, result, self.options.apply_options(), cancelled=self._cancelled)
        for warning in self.applied.warnings:  # the scan's own warnings were logged by adapter.scan
            adapter.log("warn", f"{name}: {warning}")
        result.inventory.warnings.extend(self.applied.warnings)
        title = _title(self.bv)
        stored = adapter.store_state(self.bv, title, result, self.applied)  # also records a cancelled apply's edits
        if self.applied.cancelled or self._cancelled():
            adapter.log("warn", f"{name}: applying was cancelled; the edits made so far are recorded so that "
                        f"'{MENU} > Remove Annotations' can undo them, and no report is shown.")
            return
        inventory = result.inventory
        if inventory.empty:
            _notify(f"No kernel callback registration was found in {name}.", level="warn")
        else:
            adapter.log("info", f"{name}: {len(inventory.registrations)} registrations, "
                        f"{len(inventory.callbacks())} callbacks, {len(inventory.unpaired())} unpaired; "
                        f"{self.applied.created} functions created, {self.applied.renamed} renamed, "
                        f"{self.applied.typed} typed")
        if self.options.show_report:
            adapter.show_report(self.bv, title, stored["markdown"], stored["plaintext"])
        self.completed = True


class ShowReportTask(_Task):
    """Show the report stored by the last scan."""

    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "loading the report", options)

    def _run(self) -> None:
        stored = adapter.stored_state(self.bv)
        if stored is None:
            _notify(f"No stored report for {_view_name(self.bv)}; run '{MENU} > Scan Callbacks' first.", level="warn")
            return
        adapter.show_report(self.bv, str(stored.get("title") or _title(self.bv)),
                            str(stored.get("markdown") or ""), str(stored.get("plaintext") or ""))
        self.completed = True


class ExportTask(_Task):
    """Write the JSON export of the last scan to a file."""

    def __init__(self, bv, path: str, options: Optional[Options] = None) -> None:
        super().__init__(bv, "exporting JSON", options)
        self.path = path

    def _run(self) -> None:
        stored = adapter.stored_state(self.bv)
        if stored is None or not isinstance(stored.get("json"), str):
            _notify(f"No stored inventory for {_view_name(self.bv)}; run '{MENU} > Scan Callbacks' first.",
                    level="warn")
            return
        with open(self.path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(stored["json"])
        _notify(f"Wrote the callback inventory to {self.path}.")
        self.completed = True


class RemoveTask(_Task):
    """Remove the comments, tags and names the plugin added."""

    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "removing annotations", options)
        self.counts = (0, 0, 0)
        self.problems: List[str] = []

    def _run(self) -> None:
        self.counts = adapter.remove_annotations(self.bv, cancelled=self._cancelled, problems=self.problems)
        comments, tags, names = self.counts
        if self._cancelled():
            _notify(f"Removing annotations was cancelled after {comments} comments, {tags} tag sites and {names} "
                    f"names; run it again to remove the rest from {_view_name(self.bv)}.", level="warn")
            return
        failed = (f"; {len(self.problems)} problem{'s' if len(self.problems) != 1 else ''} kept some of them for a "
                  "later run (see the log)") if self.problems else ""
        _notify(f"Removed {comments} comments, {tags} tag sites and {names} names from {_view_name(self.bv)}{failed}.",
                level="warn" if self.problems else "info")
        self.completed = True


# commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def scan_view(bv) -> Optional[ScanTask]:
    """Command: inventory the view's callback registrations."""
    return _launch(bv, ScanTask(bv))  # type: ignore[return-value]


def show_last_report(bv) -> Optional[ShowReportTask]:
    """Command: show the report stored by the last scan."""
    return _launch(bv, ShowReportTask(bv))  # type: ignore[return-value]


def export_json(bv) -> Optional[ExportTask]:
    """Command: ask for a file name and write the last scan's JSON export."""
    path = bn.get_save_filename_input("Export the callback inventory as JSON", "json",
                                      f"{_view_name(bv)}.callbacks.json")
    if not path:
        return None
    if isinstance(path, bytes):
        path = path.decode("utf-8", "replace")
    return _launch(bv, ExportTask(bv, str(path)))  # type: ignore[return-value]


def remove_annotations_command(bv) -> Optional[RemoveTask]:
    """Command: remove the plugin's comments, tags and names (asks first in the UI)."""
    if adapter.ui_enabled():
        answer = bn.show_message_box(MENU, f"Remove every {adapter.COMMENT_PREFIX} comment line, every "
                                     f"'{adapter.TAG_TYPE}' tag this plugin added and the names it gave? Other "
                                     "comment text is kept; created functions and applied types stay (use Undo "
                                     "to revert a scan completely).",
                                     bn.MessageBoxButtonSet.YesNoButtonSet, bn.MessageBoxIcon.QuestionIcon)
        if answer != bn.MessageBoxButtonResult.YesButton:
            return None
    return _launch(bv, RemoveTask(bv))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


def _has_report(bv) -> bool:
    """Menu check, called by the UI on every redraw: O(1), it reads only the stored-state marker."""
    return bv is not None and adapter.has_stored_state(bv)


COMMANDS = (
    ("register", "Scan Callbacks", "Inventory the kernel callbacks this driver registers", scan_view, _has_view),
    ("register", "Show Last Report", "Show the report stored by the last scan", show_last_report, _has_report),
    ("register", "Export JSON...", "Write the last scan's inventory as JSON", export_json, _has_report),
    ("register", "Remove Annotations", "Remove the comments, tags and names this plugin added",
     remove_annotations_command, _has_view),
)


def register() -> None:
    """Register settings and commands; later calls do nothing once everything is registered.

    Each command is registered through its own guard: one that fails is logged at warn
    level and the others are still registered, and a later call retries only the ones
    that are missing (``_REGISTERED`` turns true only when all of them are in).
    """
    global _REGISTERED
    if _REGISTERED:
        return
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    missing = 0
    for method, name, description, action, check in COMMANDS:
        if name in _COMMANDS_DONE:
            continue
        try:
            getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
        except Exception as exc:  # one command that cannot be registered never costs the others
            missing += 1
            adapter.log("warn", f"the command {name!r} could not be registered ({type(exc).__name__}: {exc}); "
                        "the next plugin load retries it")
            continue
        _COMMANDS_DONE.add(name)
    _REGISTERED = not missing
    if _REGISTERED:
        _COMMANDS_DONE.clear()
