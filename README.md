# Kernel Callback Inventory

A Binary Ninja plugin that lists the kernel callbacks a Windows driver registers. It finds every call of the
process, thread and image notify APIs, `ObRegisterCallbacks`, `CmRegisterCallback(Ex)`, `FltRegisterFilter`,
`FwpsCalloutRegister0` to `3`, the bug check and power setting callback APIs and `ExRegisterCallback`, decodes the
registration structures they take, creates, names and types the callback functions, and pairs each registration
with the unregistration that undoes it. The result is a Markdown report, a JSON export, and comments and tags at
the registration sites.

Everything is read statically from Binary Ninja's analysis of the driver; nothing is loaded or run.

## What it covers

| API | Callbacks found | Paired with |
|---|---|---|
| `PsSetCreateProcessNotifyRoutine`, `...Ex`, `...Ex2` | the notify routine | the same API with `Remove = TRUE` |
| `PsSetCreateThreadNotifyRoutine`, `...Ex` | the notify routine | `PsRemoveCreateThreadNotifyRoutine` |
| `PsSetLoadImageNotifyRoutine`, `...Ex` | the notify routine | `PsRemoveLoadImageNotifyRoutine` |
| `ObRegisterCallbacks` | pre and post operation callbacks per object type, from `OB_CALLBACK_REGISTRATION` | `ObUnRegisterCallbacks` |
| `CmRegisterCallback`, `CmRegisterCallbackEx` | the registry callback (and the altitude for `Ex`) | `CmUnRegisterCallback` |
| `FltRegisterFilter` | every callback of `FLT_REGISTRATION`, its operation and context arrays | `FltUnregisterFilter` |
| `FwpsCalloutRegister0` to `3` | classify, notify and flow delete functions of `FWPS_CALLOUT0` to `3` | `FwpsCalloutUnregisterById0`, `FwpsCalloutUnregisterByKey0` |
| `KeRegisterBugCheckCallback`, `KeRegisterBugCheckReasonCallback` | the callback routine (with component and reason) | `KeDeregisterBugCheckCallback`, `KeDeregisterBugCheckReasonCallback` |
| `PoRegisterPowerSettingCallback` | the callback (with the setting GUID) | `PoUnregisterPowerSettingCallback` |
| `ExRegisterCallback` | the callback function (with the callback object name from `ExCreateCallback`) | `ExUnregisterCallback` |

Structure decoding:

- `OB_CALLBACK_REGISTRATION` and `OB_OPERATION_REGISTRATION`: version, altitude string, registration context
  (`RegistrationContext` in the details), and
  per entry the object type (named from the import, for example `PsProcessType`), the operations mask
  (`OB_OPERATION_HANDLE_CREATE`, `OB_OPERATION_HANDLE_DUPLICATE`) and the pre and post callbacks.
- `FLT_REGISTRATION` versions `0x0200` to `0x0203`: size (`Size` in the details), version, flags, the `FLT_OPERATION_REGISTRATION` array up
  to `IRP_MJ_OPERATION_END` with major function names (including the filter manager's pseudo operations), the
  `FLT_CONTEXT_REGISTRATION` array, the unload, instance setup, query teardown and teardown callbacks, the name
  provider callbacks and, by version, the transaction and section notification callbacks.
- `FWPS_CALLOUT0` to `3`: callout key GUID, flags, classify, notify and flow delete functions.

Layouts for 64-bit pointers (x64 and ARM64) and 32-bit pointers (x86) are supported. When code fills a field of a
global registration structure at run time (a common way to set `ObjectType` or a callback), the stored constant is
used and marked as a run-time value. Whether such a store runs before the registration (or at all: it may be
conditional) is not known statically, so a value in the image is never dropped in favour of a stored one:

- A callback field that holds a routine in the image keeps that routine in the list when code also stores into
  the field, even a single store of NULL or of another routine; both are listed as possible callbacks, with a note
  that gives both values. When code stores several different values into one field, every constant one is listed
  (with the value in the image) and the others are reported as unresolved; narrower constant stores into a field
  are assembled into its value, and stores that cannot be assembled are reported as unresolved.
- A field that decides what else is decoded (`OperationRegistrationCount`, the `OperationRegistration` and
  `ContextRegistration` array pointers, an `IRP_MJ_OPERATION_END` or `FLT_CONTEXT_END` terminator, the callout key,
  the `FLT_REGISTRATION` `Version`) and that code sets to a constant other than the image value is followed both
  ways: the entries up to the larger count, the arrays at both addresses, the entries past a terminator that only
  one of the values has and the callback fields of both `FLT_REGISTRATION` layouts are all decoded. Each such entry
  is listed with `Conditional` (and why) in its details, its callbacks (and a callback field that only one of the
  two versions has) are marked as possible callbacks, and a warning and an unresolved item name both values. A
  `Version` set at run time from a value that is not resolved may be any 2.x version: the structure is decoded with
  the image's layout and the fields of the latest layout (`0x0203`) too, so no callback field is dropped, and every
  callback field that versions after `0x0200` add is a possible callback. An image value under which the call
  cannot succeed is no alternative to a value set at run time: an image `OperationRegistrationCount` of 0, an image
  `OperationRegistration` of NULL or an image `Version` that is not 2.x is named in a note and only the run-time value
  is followed, so the entries it selects are not conditional. A WFP registration whose callout key is set at
  run time pairs through either key, but an unregistration that names only one of them leaves the pairing
  `undetermined`.
- An `ObjectType` that code sets at run time (for example from `PsThreadType`) while the image holds another
  object type keeps that type under `ObjectTypeInImage` in its entry; a note, a warning and an unresolved item name
  both types, and the callbacks of the entry are labelled "(set at run time)". An operations mask set at run time
  labels its callbacks the same way.
- Every other decoded field (the OB version, flags, object types, operation masks, context sizes and pool tags,
  the altitude string's length and buffer) that code sets at run time to a resolved value is listed under
  `SetAtRunTime` (in the registration's details, or in the operation or context entry it belongs to) and a note
  gives the value in the image. An Altitude or callback object name whose fields code sets at run time is shown
  with "(set at run time)" when the image holds a different text, and a note names the image text.

A callback is a plain fact only when it was read from image bytes nobody stores into (and, when Binary Ninja tells
the memory apart, from read-only memory); every other callback carries its source (`runtime`, `runtime-ambiguous`,
`image-writable` and so on) and, when it may never be registered, the mark "possible" with the reason. Functions are
created, renamed and typed only for confirmed callbacks (one value found for the field; a value read from writable
image memory counts, and the function list notes it); a function that is only a possible callback is listed in
the report with a note and left as it is. A major function code stored at run time is shown with
"(set at run time)" next to the callbacks of its entry, and those callbacks get the generic name (for example
`FltPreOperation_140001300`), never a name taken from a run-time value. A context type stored at run time is
marked the same way next to the context callbacks of its entry. When the image holds another major function or context
type than the one stored, both are named in an unresolved item and a warning. A field that code sets from a value that is
not resolved is listed under the registration's unresolved items (so the site comment's "N unresolved" counts it)
and is never shown with its value in the image, a fallback or as NULL: the version, the operation count and the
PreOperation and PostOperation of an operation entry are shown as `set at run time (unresolved)`; the flags (of an
FLT_REGISTRATION, an operation entry or a callout), an OB operations mask, and a context's Size and PoolTag are shown
as `unresolved` (a list `["unresolved"]` for flags and masks); an object type set at run time to a value that cannot
be named is shown as `set at run time`. An array count or pointer set that way leaves its array undecoded, with a
warning. An object type that the image holds but that no symbol names is shown as its address.
A constant stored into a field is truncated to the width of the store, as the processor does. A string or GUID that
code writes at run time (in memory that is not verified read-only) is reported as unresolved, never shown with its
text in the image.

Each decoded structure also states its memory under `ImageMemory`: `read-only`, `writable` or `not known` (from the
Binary Ninja segment that holds it). In writable or not known memory, code the analysis does not follow (a copy, a
write through a pointer) may still change a value, so a note says so, each callback read from it has the source
`image-writable` instead of `static`, and a string read from such memory (an Altitude, a callback object name, a
guessed callback object name, the callout key) ends with "(image value; writable memory, may change at run time)".
When the run-time stores into a structure could not all be read (a failed or capped search, a cancel), its details
say so under `RunTimeStores`, a note and a warning give the reason, every callback decoded from it is a possible
callback (no function is renamed or typed for it), a label taken from it and its altitude or callout key end with
"(image value; run-time stores not fully read)".
Every byte read for a value counts: an Altitude whose `UNICODE_STRING` is read-only but whose `Buffer` is in writable
memory is marked, and `ImageMemory` covers the strings a structure points to. A major function code read from such
memory does not name its callbacks either (they get the generic name).

Pairing works by identity: the routine or callback record address (or the global both calls load it from), the
global a handle, cookie or callout id is stored to and later loaded from, or the WFP callout key. A returned handle
counts as stored to a global only when the store follows the call in the same basic block (so it runs every time
the call returns) and the result is not overwritten before it. Each registration
is reported as `paired`, `UNPAIRED` (nothing in the binary can unregister it, and every call site was read) or
`undetermined` (an identity or a `Remove` flag is not resolved, an unregistration names its target in a way that
cannot be compared, such as a constant routine against one loaded from a global, or no unregistration was found but
the scan lost call sites through a failed read, a cap or a cancel, so one may have been missed). The unpaired count
of a partial report is therefore exact, not a lower bound. The routine of a `Ps*` call whose `Remove` flag is not a constant
is a possible callback (the call may remove it). An unregistration is listed as matched (`yes`, JSON `"match": "yes"`
and `"matched": true`, site comment "matches a registration") only when it certainly undoes a `paired` registration;
one that names a callout key the registration may or may not use (set at run time, or read while run-time stores
were lost) is listed as `possibly` (`"match": "possible"`, site comment "may match a registration (undetermined)"). A process notify routine pairs only with a removal through the
same API variant, because the kernel does not remove it through another one. A callout key that an unregistration
reads while run-time stores into it could not all be read may be another key at run time: it is shown with its
reason and counts as an unresolved unregistration, so it does not make a registration `paired` or `UNPAIRED`. The
same rule holds on the registration side: a callout key decoded while the run-time stores into the `FWPS_CALLOUT`
could not all be read cannot make its registration `paired` (only another identity, such as the callout id global,
can), and the registration is `UNPAIRED` only when its group has no unregistration that names a callout key.

## Installation

Install through the Extension Manager (`Plugins > Manage Extensions`), or clone this repository into your Binary
Ninja user plugins folder. The plugin needs no third-party Python packages.

## Usage

- `Plugins > Kernel Callback Inventory > Scan Callbacks`: inventory the open driver. Depending on the settings it
  creates functions at the callback addresses, renames default-named callbacks (for example
  `ProcessNotify_1400012A0`, `FltPreCreate_140001300`), applies WDK prototypes, comments and tags the registration
  and unregistration sites, and opens the report. All changes of one scan are one undo step.
- `Plugins > Kernel Callback Inventory > Show Last Report`: show the report stored by the last scan.
- `Plugins > Kernel Callback Inventory > Export JSON...`: write the last scan's inventory as JSON.
- `Plugins > Kernel Callback Inventory > Remove Annotations`: remove the `[kcb]` comment lines, the
  `Kernel Callback` tags the plugin added (a tag of that type added by hand is kept) and the names the plugin gave. Created functions and applied prototypes stay; use Undo
  right after a scan to revert it completely. A comment, tag or name that cannot be removed (or a name that cannot
  be read) is logged at warn level and kept in the stored state, so running the command again removes it.

Names that come from a user, a PDB or an export are never changed: only functions named `sub_...` (or named by an
earlier scan) are renamed and typed, and only when they have no user type. A function whose current name or user
type cannot be read is left as it is, and the report says so. The report and the JSON export show each callback
function under the name it has in the view: a planned name that was not applied (renaming is off, no function
exists there, or the rename failed or was cancelled) is kept as `planned_name` with a note, and `renamed` and
`typed` are true only for edits the view received.

## Settings

All settings are under `Settings > Kernel Callback Inventory`.

| Key | Title | Default |
|---|---|---|
| `kernel_callback_inventory.createFunctions` | Create functions at callback addresses | on |
| `kernel_callback_inventory.renameCallbacks` | Rename default-named callbacks | on |
| `kernel_callback_inventory.applyPrototypes` | Apply WDK prototypes | on |
| `kernel_callback_inventory.annotateSites` | Comment and tag registration sites | on |
| `kernel_callback_inventory.showReport` | Show report | on |

## Limitations

- Registration structures built on the stack, or reached through a pointer loaded at run time, are reported as
  unresolved and not decoded.
- An operation or context entry that is all zero in the image and that no code stores into (typically a `.bss`
  array filled by a copy at run time) is reported as unknown, with a warning, instead of being decoded as zeros.
- Only APIs called through an import (or a jump thunk to one) or a function with the exact API name are found.
  An API resolved at run time (for example through `MmGetSystemRoutineAddress`) or called through a KMDF wrapper
  is not seen, and neither is its unregistration, so a pairing can read `UNPAIRED` for such a driver.
- A jump thunk is a function of at most two Medium Level IL instructions that ends in a jump, or in a tail call
  whose argument N is the function's own parameter N, unchanged; its callers are scanned instead (up to 4 thunks
  deep), with only the arguments the thunk passes on. A small wrapper that passes its own arguments (for example
  `return FltUnregisterFilter(gFilterHandle);`) or moves a parameter to another position is reported at the
  wrapper, and a thunk with no caller in code (only referenced by data, such as an unload routine) is reported
  at the thunk, where parameter arguments show as unresolved. An indirect jump to a registration API inside a
  larger function (a tail jump Binary Ninja did not lift as a tail call) carries no arguments and is not recorded
  as a call; each one is listed in a warning and the inventory is marked partial.
- A read from Binary Ninja that fails, a run-time store that cannot be read and every decoder or scan limit that
  is reached are logged at warn level, listed in the report's warnings (against the call site whose read lost
  data, with a note under its registration) and mark the inventory partial (counts are then lower bounds). A
  string read while such stores were lost (an Altitude or a callback object name) is marked as the image value
  with a note. At most 1024 code references into one structure are searched for run-time stores, at most
  200000 code references to the registration APIs are read, at most 2000000 symbols are looked at and one scan
  or removal processes at most 100000 callback functions, sites, tags or names (the names of at most 100000
  callback functions are read when a scan plans them, and none after a cancel); more is such a limit, reported
  as "at least N". A failed Binary Ninja call while applying or removing skips only that function, site, tag or
  name, with a warning, and a call site that cannot be analysed for any other reason is skipped with a warning
  while the rest of the scan completes.
- Run-time stores are found when they start inside a structure or up to 63 bytes before it and reach into it.
  Only stores to a constant address are seen: a store through a pointer held in a variable, or a structure
  passed to a helper function that fills it, is not. A field written that way shows its value in the image; in
  writable or not known memory it is marked as described above (`ImageMemory`, source `image-writable`), and a
  structure that is all zero in the image is never decoded: an
  `OB_CALLBACK_REGISTRATION`, `FLT_REGISTRATION`, `FWPS_CALLOUT` or Altitude `UNICODE_STRING` that is all zero and
  that nothing the analysis sees fills is reported as unknown, with a warning, never decoded as zeros.
- A `UNICODE_STRING` filled by `RtlInitUnicodeString` with a constant `DestinationString` (for example a global
  Altitude) is read from the call's source string and marked as set at run time. When the source is not a constant,
  or calls set different strings, the value is reported as unresolved.
- On a rescan, the plugin's own `Kernel Callback` tag at a site it annotated before is replaced; a tag of that
  type added there by hand is kept (a tag is the plugin's when its text is in the plugin's own format). When the
  tags at a site cannot be listed, the earlier tag may remain beside the new one, with a warning.
- The state a scan stores in the view (the report and what was annotated) is left in place when it cannot be
  read, including a state written by another version of the plugin. This is checked before any edit: no function is
  created, renamed or typed and no call site is annotated (these edits could not be recorded for
  `Remove Annotations`), and the scan's report is shown but not stored, with a warning in the report, so
  `Remove Annotations` of that version can still undo its annotations. When storing the state fails after the edits,
  the report shown names the failure (a warning in the report), and those annotations cannot be removed with
  `Remove Annotations`; Undo still reverts the scan. A rename or prototype is applied only when the function's name,
  read again just before the edit, is still a default name, so a name given while the scan ran is kept.
- Argument values are resolved from constants, loads from constant addresses and single variable definitions in
  Medium Level IL that dominate the use (the definition runs before the call on every path); a variable assigned
  on one path only, or after its use in the same block, and anything else is reported as unresolved.
- `PoRegisterPowerSettingCallback` is the only power callback API covered; `IoRegisterPlugPlayNotification`,
  `IoRegisterShutdownNotification`, `PoFxRegisterDevice` and KMDF event callbacks are not.
- A callback object name is read from a static `OBJECT_ATTRIBUTES`; otherwise it is guessed from a single
  `\Callback\...` string passed to `RtlInitUnicodeString` in the same function, and marked as guessed. When
  several `ExCreateCallback` sites store objects with different names into the global an `ExRegisterCallback`
  loads, its `CallbackObject` is not resolved and an unresolved item and a warning list the names. When
  another string of that function cannot be read, a warning says the guess may be wrong.
- The WDK prototypes need the WDK types in the view (Binary Ninja's Windows kernel type libraries); without them a
  prototype with built-in C types is applied. On 32-bit x86 the prototype is declared `__stdcall`.
- Power setting GUIDs and WFP callout keys are shown as GUIDs, without names.

## Prior art

Related tools are listed below. No code from these projects is used; this implementation follows the public
Windows Driver Kit headers (`ntddk.h`, `wdm.h`, `fltkernel.h`, `fwpsk.h`) and their documentation, and this
project is not affiliated with or endorsed by any of them.

- WinObjEx64 (<https://github.com/hfiref0x/WinObjEx64>, by hfiref0x, BSD-2-Clause) lists the callbacks registered
  in a running system from kernel memory. This plugin adds a static, per-driver inventory from Binary Ninja's
  analysis, with structure decoding and unregistration pairing.
- TelemetrySourcerer (<https://github.com/jthuraisamy/TelemetrySourcerer>, by Jackson Thuraisamy, Apache-2.0)
  enumerates kernel callbacks and other telemetry sources on a live system. This plugin adds an offline view of
  what one driver registers and where.
- Windows Driver Analyzer (<https://github.com/shareef12/driveranalyzer>, MIT) is a Binary Ninja plugin that labels
  WDM IRP dispatch routines and finds IOCTLs. This plugin adds notification, object, registry, mini-filter and WFP
  callbacks.
- Driver Triage (<https://github.com/y637F9QQ2x/driver-triage>, this suite, MIT) covers a driver's dispatch table,
  FastIo and KMDF callbacks, and Mini-Filter Forced-Access-Check Omission
  (<https://github.com/y637F9QQ2x/minifilter-forced-access>, this suite, MIT) checks one mini-filter bug class.
  This plugin is complementary and adds the inventory of notification and filter callbacks.
- The Windows driver samples (<https://github.com/microsoft/Windows-driver-samples>, Microsoft, MS-PL) show the
  registration patterns this plugin recognises; no sample code or binary is included here.

## Development

Run the tests the way CI does, under CPython 3.10 to 3.13:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

Core line and branch coverage must stay at or above 90 percent (`fail_under` enforces it). The tests use an
offline stand-in for the Binary Ninja API and synthetic driver images built by the tests; no real binaries are
included.

Opt-in test environment variables (off by default):

| Variable | Effect |
|---|---|
| `KERNEL_CALLBACK_INVENTORY_PERF` | Enable the opt-in clock bound in the fuzz test (the work runs either way). |
| `BN_PYTHON_API` | Point the API-conformance test at a specific Binary Ninja `python` directory. |

## License

Third-party notices for the two files copied or derived from other projects are kept next to them:
`.github/PROVENANCE.md` (GitHub Actions sample workflow) and `tests/fake_binaryninja/PROVENANCE.md` (the
offline Binary Ninja API stand-in, derived from the Binary Ninja Python API and not affiliated with or
endorsed by Vector 35).

MIT, see [LICENSE](LICENSE).
