"""Offline stand-in for the parts of the Binary Ninja Python API used by this plugin (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_api_conformance.py`` when an installation is present)
so that wrong argument lists fail here as they would in the product.
Module-level lists record what the plugin did; ``reset()`` clears every piece
of shared state between tests.

Medium Level IL is modelled by :class:`MLIL` nodes that a test builds per
function (``Function.set_mlil``); ``BinaryView.get_code_refs`` derives code
references from the constants in those trees, as analysis would.
``BinaryView.parse_type_string`` parses a C function declaration and, like the
real type parser, raises ``SyntaxError`` for a type name it does not know
(``BinaryView.known_types`` lists the names available beyond the built-in C types).
"""

from __future__ import annotations

import enum
import json
import re
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# enums (names and values of the public API)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


# shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False}


def queue_response(function: str, value: Any) -> None:
    """Script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def reset() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    STATE["ui"] = False
    PluginCommand.reset()
    Settings.reset()



# logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Callable,
                           is_valid: Optional[Callable] = None) -> None:
        cls._add("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable,
                              is_valid: Optional[Callable] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_double(self, key: str, resource: Any = None) -> float:
        return float(self._get(key, resource, "number"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, resource, "string"))

    def get_string_list(self, key: str, resource: Any = None) -> List[str]:
        return list(self._get(key, resource, "array") or [])

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_double(self, key: str, value: float, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, float(value), resource, "number")

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource, "number")

    def set_string(self, key: str, value: str, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource, "string")


# background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def get_open_filename_input(prompt: str, ext: str = "") -> Optional[str]:
    return _answer("get_open_filename_input", (prompt, ext))


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Optional[str]:
    return _answer("get_save_filename_input", (prompt, ext, default_name))


def get_directory_name_input(prompt: str, default_name: str = "") -> Optional[str]:
    return _answer("get_directory_name_input", (prompt, default_name))


def get_text_line_input(prompt: str, title: str) -> Optional[str]:
    return _answer("get_text_line_input", (prompt, title))


def get_choice_input(prompt: str, title: str, choices: List[str]) -> Optional[int]:
    return _answer("get_choice_input", (prompt, title, list(choices)))


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


def show_plain_text_report(title: str, contents: str) -> None:
    REPORTS.append((None, title, contents, contents))




# IL enums (names and values of the public API)


class MediumLevelILOperation(enum.IntEnum):
    MLIL_NOP = 0
    MLIL_SET_VAR = 1
    MLIL_LOAD = 6
    MLIL_LOAD_STRUCT = 7
    MLIL_STORE = 8
    MLIL_STORE_STRUCT = 9
    MLIL_VAR = 10
    MLIL_ADDRESS_OF = 13
    MLIL_ADDRESS_OF_FIELD = 14
    MLIL_CONST = 17
    MLIL_CONST_PTR = 19
    MLIL_EXTERN_PTR = 20
    MLIL_IMPORT = 22
    MLIL_ADD = 23
    MLIL_SX = 50
    MLIL_ZX = 51
    MLIL_LOW_PART = 52
    MLIL_JUMP = 53
    MLIL_CALL = 56
    MLIL_CALL_UNTYPED = 57
    MLIL_TAILCALL = 83


class RegisterValueType(enum.IntEnum):
    UndeterminedValue = 0
    EntryValue = 1
    ConstantValue = 2
    ConstantPointerValue = 3
    ExternalPointerValue = 4
    StackFrameOffset = 5
    ReturnAddressValue = 6
    ImportedAddressValue = 7


# core objects


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    def __init__(self, name: str, arch: Optional[Architecture] = None) -> None:
        self.name = name
        self.arch = arch

    def __repr__(self) -> str:
        return f"<platform: {self.name}>"


class QualifiedName:
    """Just enough of ``types.QualifiedName``: hashable, compares equal to its string form."""

    def __init__(self, name: Any = None) -> None:
        if isinstance(name, QualifiedName):
            self.name = list(name.name)
        elif isinstance(name, (list, tuple)):
            self.name = [str(n) for n in name]
        else:
            self.name = [] if name is None else [str(name)]

    def __str__(self) -> str:
        return "::".join(self.name)

    def __repr__(self) -> str:
        return repr(str(self))

    def __hash__(self) -> int:
        return hash(str(self))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QualifiedName):
            return self.name == other.name
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented


class Type:
    """A parsed function type; ``text`` is the declaration without its name."""

    def __init__(self, text: str) -> None:
        self.text = text

    def immutable_copy(self) -> "Type":
        return self

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        if isinstance(sym_type, str):
            sym_type = SymbolType[sym_type]
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}{' (auto)' if self.auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


def auto_symbol(sym_type: SymbolType, addr: int, name: str) -> CoreSymbol:
    """Test helper: a symbol as analysis or a loader would create it."""
    return CoreSymbol(sym_type, addr, name, auto=True)


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable) -> None:
        self._start = start
        self._length = length
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    def __repr__(self) -> str:
        return f"<segment: {self.start:#x}-{self.end:#x}>"


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self._display_name = ""
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def display_name(self) -> str:
        return self._display_name or self.filename.replace("\\", "/").rsplit("/", 1)[-1]

    @display_name.setter
    def display_name(self, value: str) -> None:
        self._display_name = str(value)


# Medium Level IL


class Variable:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<var {self.name}>"


class RegisterValue:
    def __init__(self, type: RegisterValueType = RegisterValueType.UndeterminedValue, value: int = 0) -> None:
        self.type = type
        self.value = value


class MLIL:
    """One MLIL expression or instruction: ``op`` names the operation, keywords become attributes.

    Child expressions are given as keywords (``src``, ``dest``, ``left``, ``right``,
    ``params``); ``operands`` lists them in that order, as the real API does.
    """

    _CHILD_FIELDS = ("dest", "src", "left", "right", "params")

    def __init__(self, op: str, address: int = 0, *, value: Optional[RegisterValue] = None, **fields: Any) -> None:
        self.operation = MediumLevelILOperation[op]
        self.address = address
        self.function: Optional["MediumLevelILFunction"] = None
        self.instr_index: Optional[int] = None
        self.size = fields.pop("size", 8)
        self._value = value
        for name, item in fields.items():
            setattr(self, name, item)
        self._fields = fields

    @property
    def value(self) -> RegisterValue:
        if self._value is not None:
            return self._value
        if self.operation in (MediumLevelILOperation.MLIL_CONST, MediumLevelILOperation.MLIL_CONST_PTR):
            kind = (RegisterValueType.ConstantPointerValue if self.operation == MediumLevelILOperation.MLIL_CONST_PTR
                    else RegisterValueType.ConstantValue)
            return RegisterValue(kind, self.constant)
        return RegisterValue()

    @property
    def operands(self) -> List[Any]:
        return [self._fields[name] for name in self._CHILD_FIELDS if name in self._fields] + \
            [v for k, v in self._fields.items() if k not in self._CHILD_FIELDS and k not in ("output", "constant",
                                                                                             "offset")]

    def _attach(self, function: "MediumLevelILFunction", index: Optional[int]) -> None:
        self.function = function
        self.instr_index = index
        for child in self.operands:
            for sub in (child if isinstance(child, (list, tuple)) else (child,)):
                if isinstance(sub, MLIL):
                    sub._attach(function, index)
                    if not sub.address:
                        sub.address = self.address

    @property
    def il_basic_block(self) -> Optional["BasicBlock"]:
        """The basic block of the instruction (``None`` for an expression outside a function)."""
        if self.function is None or self.instr_index is None:
            return None
        return self.function.block_of(self.instr_index)

    def __repr__(self) -> str:
        return f"<{self.operation.name} @ {self.address:#x}>"


class BasicBlock:
    """An IL basic block: instruction indexes ``[start, end)``."""

    def __init__(self, start: int, end: int, function: Optional["MediumLevelILFunction"] = None) -> None:
        self.start = start
        self.end = end
        self._function = function

    @property
    def dominators(self) -> List["BasicBlock"]:
        """The blocks that dominate this one (itself included, as Binary Ninja lists them).

        Without a test's ``dominator_starts`` the blocks form a straight line, so every
        earlier block dominates a later one.
        """
        function = self._function
        if function is None:
            return [self]
        starts = function.dominator_starts.get(self.start)
        if starts is None:
            starts = [s for s in function.block_starts if s <= self.start]
        return [function.block_of(s) for s in starts]


def const(value: int, op: str = "MLIL_CONST_PTR") -> MLIL:
    """Test helper: a constant expression."""
    return MLIL(op, constant=value)


def load(address: int, size: int = 8) -> MLIL:
    """Test helper: a load from a constant address."""
    return MLIL("MLIL_LOAD", src=const(address), size=size)


def call(address: int, target: int, *params: MLIL, output: Sequence[Variable] = (), op: str = "MLIL_CALL",
         dest_op: str = "MLIL_IMPORT") -> MLIL:
    """Test helper: a call of ``target`` at ``address``."""
    return MLIL(op, address, dest=MLIL(dest_op, constant=target), params=list(params), output=list(output))


class MediumLevelILFunction:
    def __init__(self, source_function: "Function", instructions: Sequence[MLIL]) -> None:
        self.source_function = source_function
        self._instructions = list(instructions)
        #: Start indexes of the basic blocks (one block holds every instruction unless a test splits it).
        self.block_starts: List[int] = [0]
        #: Test hook: block start -> the starts of the blocks that dominate it (default: a straight line).
        self.dominator_starts: Dict[int, List[int]] = {}
        for index, instruction in enumerate(self._instructions):
            instruction._attach(self, index)

    def split_blocks(self, *starts: int) -> None:
        """Test helper: make new basic blocks start at the instruction indexes ``starts``."""
        self.block_starts = sorted({0, *starts})

    def block_of(self, index: int) -> BasicBlock:
        starts = self.block_starts
        begin = max(s for s in starts if s <= index)
        later = [s for s in starts if s > index]
        return BasicBlock(begin, later[0] if later else len(self._instructions), self)

    @property
    def instructions(self) -> Iterator[MLIL]:
        yield from self._instructions

    def __len__(self) -> int:
        return len(self._instructions)

    def __getitem__(self, index: int) -> MLIL:
        if not isinstance(index, int) or index < 0:
            raise IndexError(index)
        return self._instructions[index]

    def get_var_definitions(self, var: Variable) -> List[MLIL]:
        return [i for i in self._instructions
                if i.operation == MediumLevelILOperation.MLIL_SET_VAR and getattr(i, "dest", None) is var]


class LowLevelILInstruction:
    def __init__(self, mlils: Sequence[MLIL]) -> None:
        self._mlils = list(mlils)

    @property
    def mlil(self) -> Optional[MLIL]:
        return self._mlils[0] if self._mlils else None

    @property
    def mlils(self) -> List[MLIL]:
        return list(self._mlils)


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    def __init__(self, type: TagType, data: str) -> None:
        self.type = type
        self.data = data


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Optional[Platform] = None, size: int = 0x100) -> None:
        self._view = view
        self._start = start
        self._platform = platform
        self.size = size
        self.comments: Dict[int, str] = {}
        self._mlil: Optional[MediumLevelILFunction] = None
        self._type: Optional[Type] = None
        self._user_type = False
        self.address_tags: Dict[int, List[Tag]] = {}
        self._parameters: List[Variable] = []

    def set_mlil(self, instructions: Sequence[MLIL]) -> MediumLevelILFunction:
        """Test helper: the function's MLIL instructions."""
        self._mlil = MediumLevelILFunction(self, instructions)
        return self._mlil

    def set_parameters(self, *variables: Variable) -> None:
        """Test helper: the function's incoming parameter variables, in order."""
        self._parameters = list(variables)

    @property
    def parameter_vars(self) -> List[Variable]:
        """The incoming parameter variables in order (the real API returns an indexable ParameterVariables)."""
        return list(self._parameters)

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def arch(self) -> Optional[Architecture]:
        return self._platform.arch if self._platform is not None else self._view.arch

    @property
    def symbol(self) -> CoreSymbol:
        found = self._view.get_symbol_at(self._start)
        return found if found is not None else auto_symbol(SymbolType.FunctionSymbol, self._start,
                                                           f"sub_{self._start:x}")

    @property
    def name(self) -> str:
        return self.symbol.name

    @property
    def mlil(self) -> Optional[MediumLevelILFunction]:
        return self._mlil

    def get_llil_at(self, addr: int, arch: Optional[Architecture] = None) -> Optional[LowLevelILInstruction]:
        if self._mlil is None:
            return None
        found = [instruction for instruction in self._mlil.instructions if instruction.address == addr]
        return LowLevelILInstruction(found) if found else None

    @property
    def type(self) -> Optional[Type]:
        return self._type

    @property
    def has_user_type(self) -> bool:
        return self._user_type

    def set_user_type(self, value: Any) -> None:
        if isinstance(value, str):
            value, _ = self._view.parse_type_string(value)
        if not isinstance(value, Type):
            raise TypeError("set_user_type needs a Type")
        self._view.mutations.append(("function_type", self._start))
        self._type = value.immutable_copy()
        self._user_type = True

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._view.mutations.append(("function_comment", addr))
        self.comments[addr] = comment

    def add_tag(self, tag_type: str, data: str, addr: Optional[int] = None, auto: bool = False,
                arch: Optional[Architecture] = None) -> None:
        found = self._view.get_tag_type(tag_type)
        if found is None:
            return
        self._view.mutations.append(("tag", addr))
        self.address_tags.setdefault(addr if addr is not None else -1, []).append(Tag(found, data))

    def remove_user_address_tags_of_type(self, addr: int, tag_type: str, arch: Any = None) -> None:
        tags = self.address_tags.get(addr, [])
        self.address_tags[addr] = [t for t in tags if t.type.name != tag_type]
        if not self.address_tags[addr]:
            del self.address_tags[addr]

    def get_tags_at(self, addr: int, arch: Optional[Architecture] = None, auto: Optional[bool] = None) -> List[Tag]:
        return list(self.address_tags.get(addr, []))

    def remove_user_address_tag(self, addr: int, tag: Tag, arch: Optional[Architecture] = None) -> None:
        tags = [t for t in self.address_tags.get(addr, []) if t is not tag]
        if tags:
            self.address_tags[addr] = tags
        else:
            self.address_tags.pop(addr, None)

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


class ReferenceSource:
    def __init__(self, function: Optional[Function], arch: Optional[Architecture], address: int) -> None:
        self.function = function
        self.arch = arch
        self.address = address


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


_C_BUILTINS = {"void", "char", "int", "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t",
               "uint64_t", "size_t", "bool", "const", "struct", "__stdcall", "__cdecl"}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DECL = re.compile(r"^\s*(?P<ret>[A-Za-z_][A-Za-z0-9_ *]*?)\s*(?P<cc>__stdcall\s+|__cdecl\s+)?"
                   r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\((?P<params>[^()]*)\)\s*;?\s*$")


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` used by the plugin."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, segments: Optional[Sequence[Segment]] = None,
                 view_type: str = "PE", filename: str = "driver.sys") -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch if arch is not None else Architecture()
        self.platform = platform if platform is not None else Platform("windows-x86_64", self.arch)
        self.view_type = view_type
        self.file = FileMetadata(filename)
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self.comments: Dict[int, str] = {}
        self._functions: Dict[int, Function] = {}
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, CoreSymbol] = {}
        self._metadata: Dict[str, Any] = {}
        self._tag_types: Dict[str, TagType] = {}
        self.known_types: set = set()
        self.undo_groups = 0
        self.open_undo: Optional[str] = None
        self.mutations: List[tuple] = []
        self.reads: List[tuple] = []
        self.reverted = 0
        self._snapshots: List[tuple] = []

    # -- state snapshots for revert
    def _snapshot(self) -> tuple:
        return (dict(self._user_symbols), dict(self.comments), dict(self._functions),
                {a: (dict(f.comments), f._type, f._user_type, {k: list(v) for k, v in f.address_tags.items()})
                 for a, f in self._functions.items()}, dict(self._metadata))

    def _restore(self, snap: tuple) -> None:
        self._user_symbols, self.comments, self._functions, state, self._metadata = snap
        for addr, func in self._functions.items():
            comments, func._type, func._user_type, tags = state.get(addr, ({}, None, False, {}))
            func.comments = dict(comments)
            func.address_tags = {k: list(v) for k, v in tags.items()}
        self.reverted += 1

    @property
    def address_comments(self) -> Dict[int, str]:
        return dict(self.comments)

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    def read(self, addr: int, length: int) -> bytes:
        self.reads.append((addr, length))
        lo = max(addr, self._start) - self._start
        hi = min(addr + length, self.end) - self._start
        return bytes(self._data[lo:hi]) if hi > lo and addr >= self._start else b""

    def write(self, addr: int, data: bytes, except_on_relocation: bool = True) -> int:
        offset = addr - self._start
        if offset < 0 or offset + len(data) > len(self._data):
            return 0
        self._data[offset:offset + len(data)] = data
        return len(data)

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        return next((s for s in self._segments if s.start <= addr < s.end), None)

    # -- functions
    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def add_fake_function(self, start: int, size: int = 0x100) -> Function:
        """Test helper (not part of the real API): a function found by analysis."""
        func = Function(self, start, self.platform, size)
        self._functions[start] = func
        return func

    def create_user_function(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        self.mutations.append(("create_function", addr))
        func = Function(self, addr, plat or self.platform)
        self._functions[addr] = func
        return func

    def get_function_at(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        return self._functions.get(addr)

    def get_functions_containing(self, addr: int, plat: Optional[Platform] = None) -> List[Function]:
        return [f for a, f in sorted(self._functions.items()) if a <= addr < a + f.size]

    def get_code_refs(self, addr: int, length: Optional[int] = None,
                      max_items: Optional[int] = None) -> Iterator[ReferenceSource]:
        end = addr + (length or 1)
        found = []
        for func in self.functions:
            if func.mlil is None:
                continue
            for instruction in func.mlil.instructions:
                if any(addr <= c < end for c in _constants(instruction)):
                    found.append(ReferenceSource(func, func.arch, instruction.address))
        yield from found[:max_items] if max_items is not None else found

    # -- symbols
    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym.auto = True
        self._auto_symbols[sym.address] = sym

    def undefine_user_symbol(self, sym: CoreSymbol) -> None:
        self._user_symbols.pop(sym.address, None)
        self.mutations.append(("undefine_symbol", sym.address))

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return self._user_symbols.get(addr) or self._auto_symbols.get(addr)

    def get_symbols(self, start: Optional[int] = None, length: Optional[int] = None,
                    namespace: Any = None) -> List[CoreSymbol]:
        addresses = sorted(set(self._user_symbols) | set(self._auto_symbols))
        if start is not None:
            end = start + (length if length is not None else 1)
            addresses = [a for a in addresses if start <= a < end]
        return [self.get_symbol_at(a) for a in addresses]

    # -- tags
    def create_tag_type(self, name: str, icon: str) -> TagType:
        self._tag_types[name] = TagType(name, icon)
        self.mutations.append(("tag_type", name))
        return self._tag_types[name]

    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self._tag_types.get(name)

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    def remove_metadata(self, key: str) -> None:
        self._metadata.pop(key, None)

    # -- comments
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.mutations.append(("comment", addr))
        self.comments[addr] = comment

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    @contextmanager
    def undoable_transaction(self):
        self.undo_groups += 1
        self.open_undo = "transaction"
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise
        finally:
            self.open_undo = None

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.open_undo = f"undo-{self.undo_groups}"
        self._snapshots.append(self._snapshot())
        return self.open_undo

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        self.open_undo = None
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        self.open_undo = None
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- types
    def parse_type_string(self, text: str, import_dependencies: bool = True) -> Tuple[Type, QualifiedName]:
        if not isinstance(text, str):
            raise ValueError("Source must be a string")
        match = _DECL.match(text)
        if match is None:
            raise SyntaxError(f"cannot parse {text!r}")
        known = _C_BUILTINS | set(self.known_types)
        pieces = [match.group("ret")] + [p for p in match.group("params").split(",") if p.strip()]
        for piece in pieces:
            words = _IDENT.findall(piece)
            type_words = words if piece is pieces[0] else words[:-1]
            for word in type_words:
                if word not in known:
                    raise SyntaxError(f"unknown type name '{word}'")
        declaration = f"{match.group('ret')} {match.group('cc') or ''}({match.group('params')})"
        return Type(" ".join(declaration.split())), QualifiedName(match.group("name"))

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


FakeBinaryView = BinaryView


def _constants(expr: Any, depth: int = 0) -> List[int]:
    """Every constant in an MLIL tree (what analysis would record as code references)."""
    found: List[int] = []
    if not isinstance(expr, MLIL) or depth > 64:
        return found
    if expr.operation in (MediumLevelILOperation.MLIL_CONST_PTR, MediumLevelILOperation.MLIL_IMPORT,
                          MediumLevelILOperation.MLIL_CONST, MediumLevelILOperation.MLIL_EXTERN_PTR):
        found.append(expr.constant)
    if expr.operation == MediumLevelILOperation.MLIL_ADD:
        left, right = getattr(expr, "left", None), getattr(expr, "right", None)
        if isinstance(left, MLIL) and isinstance(right, MLIL) and hasattr(left, "constant") and \
                hasattr(right, "constant"):
            found.append(left.constant + right.constant)
    if expr.operation == MediumLevelILOperation.MLIL_STORE_STRUCT:
        dest = getattr(expr, "dest", None)
        if isinstance(dest, MLIL) and hasattr(dest, "constant"):
            found.append(dest.constant + getattr(expr, "offset", 0))
    for child in expr.operands:
        for sub in (child if isinstance(child, (list, tuple)) else (child,)):
            found.extend(_constants(sub, depth + 1))
    return found
