"""Every integer field the decoders show includes the values code stores at run time.

Property and fault-injection tests over a table of every non-callback field of every
decoded structure: a run-time store that is not resolved is never shown as the static
value without a word (it leaves a note, an unresolved entry or a warning that says
"run time"), and a resolved run-time constant changes what is reported.
"""

from __future__ import annotations

import json

import pytest

from builders import UNK, Image, c, flt_registration, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory.core.flt_decode import decode_flt_registration
from kernel_callback_inventory.core.inventory import RUNTIME_KEY, analyze
from kernel_callback_inventory.core.ntstructs import read_object_attributes_name, read_unicode_string
from kernel_callback_inventory.core.ob_decode import decode_ob_registration
from kernel_callback_inventory.core.report import markdown_report, plaintext_report
from kernel_callback_inventory.core.wfp_decode import decode_wfp_callout


def _names(address):
    return f"sym_{address:x}"


def _ob(image):
    t, reg = image.text, image.data_section
    ob_registration(image, reg, operations=[(0, 1, t + 0x10, 0)])
    return reg, [site("ObRegisterCallbacks", t, c(reg), c(reg + 0x900))]


def _flt(image):
    t, reg = image.text, image.rdata
    flt_registration(image, reg, callbacks={"flt_unload": t + 0x20}, operations=[(0, 1, t + 0x30, 0)],
                     contexts=[(1, 0, t + 0x40, 0x10, b"Tag1", 0, 0)])
    return reg, [site("FltRegisterFilter", t, UNK, c(reg), c(image.data_section))]


def _wfp(image):
    t, callout = image.text, image.rdata
    wfp_callout(image, callout, classify=t + 0x50)
    return callout, [site("FwpsCalloutRegister3", t, UNK, c(callout), c(image.data_section))]


# (structure builder, field name, offset from the structure, width, a different resolved value or None when
# the field is not shown in the report).
FIELDS = [
    (_ob, "Version", 0, 2, 0x0200),
    (_ob, "OperationRegistrationCount", 2, 2, 2),
    (_ob, "Altitude.Length", 8, 2, 4),
    (_ob, "Altitude.MaximumLength", 10, 2, 16),
    (_ob, "Altitude.Buffer", 16, 8, "buffer+2"),
    (_ob, "OperationRegistration", 32, 8, "zeros"),
    (_ob, "ObjectType", 0x100, 8, 0x140007000),
    (_ob, "Operations", 0x108, 4, 2),
    (_flt, "Size", 0, 2, 100),
    (_flt, "Version", 2, 2, 0x0201),
    (_flt, "Flags", 4, 4, 1),
    (_flt, "ContextRegistration", 8, 8, "zeros"),
    (_flt, "OperationRegistration", 16, 8, "zeros"),
    (_flt, "MajorFunction", 0x100, 1, 3),
    (_flt, "operation Flags", 0x104, 4, 2),
    (_flt, "ContextType", 0x600, 2, 2),
    (_flt, "context Flags", 0x602, 2, None),
    (_flt, "context Size", 0x610, 8, 0x20),
    (_flt, "PoolTag", 0x618, 4, 0x32676154),
    (_wfp, "calloutKey low half", 0, 8, 0x1234),
    (_wfp, "calloutKey high half", 8, 8, 0x5678),
    (_wfp, "flags", 16, 4, 1),
]
IDS = [f"{build.__name__[1:]}:{name}" for build, name, *_rest in FIELDS]


def _run(build, stores=()):
    image = Image()
    base, sites = build(image)
    image.stores += [(base + offset, width, value) for offset, width, value in stores]
    result = analyze(sites, image.memory(), _names)
    (reg,) = result.registrations
    text = json.dumps({"details": reg.details, "callbacks": [(cb.role, cb.address) for cb in reg.callbacks],
                       "notes": reg.notes, "unresolved": reg.unresolved}, default=str)
    return result, text, image, base


def _run_time_mentions(result, text):
    return text.count("run time") + sum(w.count("run time") for w in result.warnings)


@pytest.mark.parametrize("value", [UNK, ld(0x140006F00)], ids=["unknown", "load"])
@pytest.mark.parametrize("build,name,offset,width,_changed", FIELDS, ids=IDS)
def test_unresolved_run_time_scalars_are_never_silent(build, name, offset, width, _changed, value):
    baseline, base_text, _image, _base = _run(build)
    result, text, _image, _base = _run(build, [(offset, width, value)])
    if name == "ObjectType" and value.kind == "load":
        assert "sym_140006f00" in text  # a type loaded from a global is named after that global
        return
    assert _run_time_mentions(result, text) > _run_time_mentions(baseline, base_text), (name, text)


@pytest.mark.parametrize("build,name,offset,width,changed", [f for f in FIELDS if f[4] is not None],
                         ids=[i for i, f in zip(IDS, FIELDS) if f[4] is not None])
def test_resolved_run_time_scalars_are_used(build, name, offset, width, changed):
    _baseline, base_text, image, base = _run(build)
    if changed == "zeros":
        changed = image.base + 0x7000
    elif changed == "buffer+2":
        changed = base + 0x80 + 2
    _result, text, _image, _base = _run(build, [(offset, width, c(changed))])
    assert text != base_text, name


def test_ob_altitude_filled_at_run_time_issue_repro():
    """The inspection repro: a zeroed OB_CALLBACK_REGISTRATION in .data filled by code, Altitude included."""
    image = Image()
    t, ob, ops, text = image.text, image.data_section, image.data_section + 0x100, image.data_section + 0x200
    image.utf16z(text, "321000")
    image.stores += [(ob, 2, UNK), (ob + 2, 2, c(1)), (ob + 8, 2, c(12)), (ob + 10, 2, c(14)), (ob + 16, 8, c(text)),
                     (ob + 32, 8, c(ops)), (ops, 8, ld(0x140007900)), (ops + 8, 4, c(1)), (ops + 16, 8, c(t + 0x10))]
    names = {0x140007900: "__imp_PsProcessType"}.get
    result = analyze([site("ObRegisterCallbacks", t, c(ob), c(ob + 0x900))], image.memory(), names)
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "321000 (set at run time)"
    assert reg.details["Version"] == "set at run time (unresolved)"
    assert any(n.startswith("Altitude is set at run time (UNICODE_STRING.Length") for n in reg.notes)
    assert reg.details["Operations"][0]["ObjectType"] == "PsProcessType"
    assert [cb.address for cb in reg.callbacks] == [t + 0x10]
    image.stores[4] = (ob + 16, 8, UNK)  # an unresolved Buffer: an explicit loss, never an empty altitude
    result = analyze([site("ObRegisterCallbacks", t, c(ob), c(ob + 0x900))], image.memory(), names)
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "unresolved" and result.partial
    assert any("UNICODE_STRING.Buffer is set at run time and is not resolved" in w for w in result.warnings)
    decoded = decode_ob_registration(image.memory(), ob)
    assert decoded.altitude is None and not decoded.altitude_runtime and not decoded.version_resolved


def test_flt_operations_in_bss_filled_at_run_time_use_the_stored_majors():
    """A zeroed operation array whose majors are stored by code: the stored majors, not 256 IRP_MJ_CREATE."""
    image = Image()
    t, reg, ops = image.text, image.rdata, image.data_section
    flt_registration(image, reg, ops_address=ops, terminate=False)
    image.stores += [(ops, 1, c(3)), (ops + 4, 4, c(1)), (ops + 8, 8, c(t + 0x10)),
                     (ops + 32, 1, c(4)), (ops + 40, 8, c(t + 0x20)), (ops + 64, 1, c(0x80))]
    decoded = decode_flt_registration(image.memory(), reg)
    assert [(op.major_name, op.flag_names, op.pre.value) for op in decoded.operations] == [
        ("IRP_MJ_READ", ["FLTFL_OPERATION_REGISTRATION_SKIP_PAGING_IO"], t + 0x10), ("IRP_MJ_WRITE", [], t + 0x20)]
    assert decoded.losses == []
    image.stores[-1] = (ops + 64, 1, UNK)  # the third major is unknown: the array end is unknown, said so
    decoded = decode_flt_registration(image.memory(), reg)
    assert [op.major_name for op in decoded.operations] == ["IRP_MJ_READ", "IRP_MJ_WRITE", "unresolved"]
    assert decoded.losses and "at least 3 operations" in decoded.losses[0]


def test_flt_contexts_and_header_fields_at_run_time():
    image = Image()
    t, reg = image.text, image.rdata
    flt_registration(image, reg, contexts=[(1, 0, t + 0x10, 0x10, b"Tag1", 0, 0)])
    ctx = reg + 0x600
    image.stores += [(ctx + 16, 8, UNK), (ctx + 24, 4, UNK), (ctx + 56, 2, ld(0x140006F00)), (reg + 2, 2, c(0x0201)),
                     (reg, 2, UNK)]
    decoded = decode_flt_registration(image.memory(), reg)
    first, second = decoded.contexts
    assert (first.size, first.size_resolved, first.pool_tag) == (None, False, "unresolved")
    assert second.type_name == "unresolved" and decoded.losses
    assert decoded.version == 0x0201 and any("Version 0x0201 is set at run time" in n for n in decoded.notes)
    assert any(n.startswith("Size is stored at run time") for n in decoded.notes)
    result = analyze([site("FltRegisterFilter", t, UNK, c(reg), c(image.data_section))], image.memory())
    assert result.registrations[0].details["Contexts"][0]["Size"] == "unresolved"
    image.stores[3] = (reg + 2, 2, c(0x0301))  # a resolved run-time version that is not 2.x is rejected
    with pytest.raises(Exception, match="not an FLT_REGISTRATION version"):
        decode_flt_registration(image.memory(), reg)
    image.stores[3] = (reg + 2, 2, UNK)  # unresolved: the static version's layout, with a note
    decoded = decode_flt_registration(image.memory(), reg)
    assert decoded.version == 0x0203 and any("decoded with the 0x0203 layout" in n for n in decoded.notes)
    image.u16(reg + 2, 0x0100)  # unresolved and the static bytes are no FLT version: the latest layout
    assert decode_flt_registration(image.memory(), reg).version == 0x0203


def test_wfp_callout_key_at_run_time():
    image = Image()
    callout = image.rdata
    wfp_callout(image, callout, key="{00000000-0000-0000-0000-000000000000}", classify=image.text)
    key = bytes(range(1, 17))
    image.stores += [(callout, 8, c(int.from_bytes(key[:8], "little"))),
                     (callout + 8, 8, c(int.from_bytes(key[8:], "little")))]
    decoded = decode_wfp_callout(image.memory(), callout, 3)
    assert decoded.key == "{04030201-0605-0807-090A-0B0C0D0E0F10}"
    assert "calloutKey is set at run time; the run-time value is shown" in decoded.notes
    image.stores[1] = (callout + 8, 8, UNK)
    decoded = decode_wfp_callout(image.memory(), callout, 3)
    assert decoded.key is None and any("calloutKey is set at run time and is not resolved" in n for n in decoded.notes)


def test_string_fields_at_run_time():
    image = Image()
    us, attributes = image.data_section, image.data_section + 0x40
    image.utf16z(image.rdata, "\\Callback\\X")
    image.stores += [(us, 2, c(22)), (us + 2, 2, c(24)), (us + 8, 8, c(image.rdata)),
                     (attributes, 4, c(48)), (attributes + 16, 8, c(us))]
    runtime = []
    assert read_object_attributes_name(image.memory(), attributes, runtime=runtime) == "\\Callback\\X"
    assert runtime == ["OBJECT_ATTRIBUTES.Length", "OBJECT_ATTRIBUTES.ObjectName", "UNICODE_STRING.Length",
                       "UNICODE_STRING.MaximumLength", "UNICODE_STRING.Buffer"]
    assert read_unicode_string(image.memory(), us) == "\\Callback\\X"  # no list: the value is still used
    image.stores.append((attributes + 16, 8, ld(0x140006F00)))
    with pytest.raises(Exception, match="ObjectName is set at run time and is not resolved"):
        read_object_attributes_name(image.memory(), attributes)


def test_cm_altitude_at_run_time_is_noted():
    image = Image()
    t, altitude = image.text, image.data_section
    image.utf16z(image.rdata, "385100")
    image.stores += [(altitude, 2, c(12)), (altitude + 2, 2, c(14)), (altitude + 8, 8, c(image.rdata))]
    result = analyze([site("CmRegisterCallbackEx", t, c(t + 0x10), c(altitude), UNK, UNK, c(0x5000), UNK)],
                     image.memory())
    (reg,) = result.registrations
    assert reg.details["Altitude"] == "385100"
    assert any(n.startswith("Altitude is set at run time") for n in reg.notes)


def test_plaintext_report_is_not_markdown_escaped():
    image = Image()
    t = image.text
    attributes = image.rdata + 0x900
    image.u32(attributes, 48)
    image.ptr(attributes + 16, image.rdata + 0x980)
    image.unicode_string(image.rdata + 0x980, "\\Callback\\PowerState", image.rdata + 0xA00)
    sites = [site("ExCreateCallback", t, c(image.data_section), c(attributes)),
             site("PsSetLoadImageNotifyRoutine", t + 0x10, c(t + 0x100), function="a|b")]
    result = analyze(sites, image.memory())
    result.warnings.append("path \\Device\\X | y")
    plain = plaintext_report(result, "T")
    assert "\\Callback\\PowerState, object stored at" in plain and "\\\\" not in plain
    assert "path \\Device\\X | y" in plain and "a|b" in plain
    markdown = markdown_report(result, "T")
    assert "\\\\Callback\\\\PowerState" in markdown and "a\\|b" in markdown


def test_wfp_all_zero_key_without_stores():
    image = Image()
    wfp_callout(image, image.rdata, key="{00000000-0000-0000-0000-000000000000}", classify=image.text)
    decoded = decode_wfp_callout(image.memory(), image.rdata, 0)
    assert decoded.key is None and any("all zero in the image" in n for n in decoded.notes)
    assert not any("run time and is not resolved" in n for n in decoded.notes)


#: Every scalar field the report shows, with a resolved run-time value and the key it is marked under.
RESOLVED = [
    (_ob, "Version", 0, 2, 0x0200, "Version"),
    (_ob, "OperationRegistrationCount", 2, 2, 1, "OperationRegistrationCount"),
    (_ob, "Operations", 0x108, 4, 3, "Operations"),
    (_flt, "Size", 0, 2, 100, "Size"),
    (_flt, "Version", 2, 2, 0x0201, "Version"),
    (_flt, "Flags", 4, 4, 1, "Flags"),
    (_flt, "MajorFunction", 0x100, 1, 3, "MajorFunction"),
    (_flt, "operation Flags", 0x104, 4, 2, "Flags"),
    (_flt, "ContextType", 0x600, 2, 2, "ContextType"),
    (_flt, "context Flags", 0x602, 2, 1, "Flags"),
    (_flt, "context Size", 0x610, 8, 0x99, "Size"),
    (_flt, "PoolTag", 0x618, 4, 0x32676154, "PoolTag"),
    (_wfp, "flags", 16, 4, 0x10, "flags"),
    (_wfp, "calloutKey", 0, 8, 0x1234, "calloutKey"),
]


def _marked(details):
    """Every field listed under the run-time marker, at the top level or in a decoded array entry."""
    found = list(details.get(RUNTIME_KEY, ()))
    for value in details.values():
        if isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict):
                    found += entry.get(RUNTIME_KEY, ())
    return found


@pytest.mark.parametrize("build,name,offset,width,value,key", RESOLVED, ids=[f"{r[0].__name__[1:]}:{r[1]}" for r in RESOLVED])
def test_resolved_run_time_scalars_are_marked_with_the_image_value(build, name, offset, width, value, key):
    """Property: a resolved run-time scalar is never a plain fact: it is marked and a note keeps the image value."""
    _baseline, base_text, _image, _base = _run(build)
    assert RUNTIME_KEY not in base_text
    result, text, _image, _base = _run(build, [(offset, width, c(value))])
    (reg,) = result.registrations
    assert key in _marked(reg.details), (name, reg.details)
    if name not in ("Version", "calloutKey") or build is _ob:
        assert any(f"is set to {value:#x} at run time" in note and "the image holds" in note for note in reg.notes), \
            (name, reg.notes)
    else:
        assert any("set at run time" in note for note in reg.notes), (name, reg.notes)


def test_the_reviewed_scalar_repros_are_marked():
    """The inspection repros: OB mask and Version, FLT MajorFunction and context Size, WFP flags."""
    image = Image()
    t, ob = image.text, image.data_section
    ob_registration(image, ob, operations=[(0, 1, t + 0x10, 0)])
    image.stores += [(ob + 0x108, 4, c(3)), (ob, 2, c(0x0200))]
    (reg,) = analyze([site("ObRegisterCallbacks", t, c(ob), c(ob + 0x900))], image.memory(), _names).registrations
    assert reg.details["Operations"][0]["Operations"] == ["OB_OPERATION_HANDLE_CREATE", "OB_OPERATION_HANDLE_DUPLICATE"]
    assert reg.details[RUNTIME_KEY] == ["Version"] and reg.details["Operations"][0][RUNTIME_KEY] == ["Operations"]
    assert "OperationRegistration[0].Operations is set to 0x3 at run time (the image holds 0x1); the run-time value " \
        "is shown" in reg.notes
    assert "Version is set to 0x200 at run time (the image holds 0x100); the run-time value is shown" in reg.notes
    plain = plaintext_report(analyze([site("ObRegisterCallbacks", t, c(ob), c(ob + 0x900))], image.memory(), _names),
                             "T")
    assert "SetAtRunTime Operations" in plain and "the image holds 0x1" in plain
