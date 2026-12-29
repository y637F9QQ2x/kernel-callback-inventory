"""Markdown, plain-text and JSON output."""

from __future__ import annotations

import json

from builders import STACK, UNK, Image, c, flt_registration, ld, site
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.model import Inventory
from kernel_callback_inventory.core.naming import plan_functions
from kernel_callback_inventory.core.report import (JSON_FORMAT, json_text, markdown_report, plaintext_report,
                                                   to_json)


def sample():
    image = Image()
    t = image.text
    flt_registration(image, image.rdata, callbacks={"flt_unload": t + 0x100},
                     operations=[(0, 0, t + 0x200, 0)], contexts=[(2, 0, 0, (1 << 64) - 1, b"T|x`", 0, 0)])
    image.utf16z(image.rdata + 0x900, "\\Callback\\Foo")
    sites = [site("FltRegisterFilter", t + 0x10, UNK, c(image.rdata), c(image.data_section), function="Drv|Entry"),
             site("FltUnregisterFilter", t + 0x20, ld(image.data_section)),
             site("ObUnRegisterCallbacks", t + 0x30, UNK),
             site("PsSetCreateProcessNotifyRoutine", t + 0x40, ld(0x5000), UNK),
             site("ExCreateCallback", t + 0x50, c(image.data_section + 8), STACK),
             site("RtlInitUnicodeString", t + 0x51, STACK, c(image.rdata + 0x900)),
             site("ExCreateCallback", t + 0x52, STACK, STACK, start=0x99)]
    result = analyze(sites, image.memory())
    result.warnings.append("a|warning")
    return result, plan_functions(result, {t + 0x200: "MyPre"}.get)


def test_markdown_sections_and_escaping():
    result, plans = sample()
    text = markdown_report(result, "Title", plans)
    assert text.startswith("# Title\n")
    for heading in ("## Registrations", "## Details", "## Unregistrations", "## Callback objects (ExCreateCallback)",
                    "## Callback functions", "## Warnings"):
        assert heading in text, heading
    assert "Drv\\|Entry" in text and "a\\|warning" in text
    assert "FilterUnload_140001100" in text and "kept the existing name MyPre" in text
    assert "Size variable" in text and "PostOperation none" in text
    assert "handle in [0x140005000]" in text and "| unresolved | no |" in text
    assert "\\\\Callback\\\\Foo (guessed" in text and "name not resolved" in text  # backslashes escaped
    assert "| undetermined |" in text
    assert "Unresolved:" in text and "Note:" in text


def test_partial_and_empty_reports():
    empty = Inventory()
    assert "No callback registration or unregistration call was found." in markdown_report(empty, "T")
    result, _plans = sample()
    result.partial = True
    text = markdown_report(result, "T")
    assert "lower bound" in text and "at least 2 registrations" in text


def test_plaintext_has_no_table_syntax():
    result, plans = sample()
    text = plaintext_report(result, "Title", plans)
    assert "|---" not in text and not any(line.startswith("#") for line in text.split("\n"))
    assert text.startswith("Title")


def test_json_export():
    result, plans = sample()
    data = to_json(result, plans)
    assert data["format"] == JSON_FORMAT and data["version"] == 1 and data["partial"] is False
    assert data["registrations"][0]["api"] == "FltRegisterFilter"
    assert data["registrations"][0]["callbacks"][0] == {"role": "flt_unload", "address": 0x140001100, "detail": "",
                                                        "source": "static"}
    assert data["unregistrations"][0]["identity"] == ["load", 0x140005000]
    assert data["unregistrations"][1]["identity"] is None
    assert {f["name"] for f in data["functions"]} >= {"FilterUnload_140001100", "MyPre"}
    assert json.loads(json_text(result, plans)) == json.loads(json.dumps(data))
    assert json_text(Inventory()).endswith("\n")
