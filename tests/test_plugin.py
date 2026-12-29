"""Commands, settings and background tasks."""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from kernel_callback_inventory import bn_adapter as adapter
from kernel_callback_inventory import plugin
from test_adapter import Driver


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    return {c["name"].split("\\", 1)[1]: c for c in bn.PluginCommand.registered}


def test_register_is_idempotent_and_registers_settings(registered, monkeypatch):
    assert set(registered) == {"Scan Callbacks", "Show Last Report", "Export JSON...", "Remove Annotations"}
    settings = bn.Settings()
    for key, props in plugin.SETTINGS:
        assert settings.contains(f"kernel_callback_inventory.{key}") and props["title"]
    before = len(bn.PluginCommand.registered)
    plugin.register()
    assert len(bn.PluginCommand.registered) == before


def test_register_survives_a_settings_failure(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(plugin, "_register_settings", lambda: 1 / 0)
    plugin.register()
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)
    assert any("defaults are used" in entry[1] for entry in bn.LOG)


def test_setting_registration_refused(monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, props: False)
    plugin._register_settings()
    assert any("could not be registered" in entry[1] for entry in bn.LOG)


def test_options_follow_the_settings(registered):
    bv = bn.BinaryView(b"")
    assert plugin.Options.from_settings(bv) == plugin.Options()
    bn.Settings().set_bool("kernel_callback_inventory.renameCallbacks", False)
    bn.Settings().set_bool("kernel_callback_inventory.showReport", False)
    options = plugin.Options.from_settings(bv)
    assert not options.rename and not options.show_report and options.create_functions
    assert options.apply_options() == adapter.ApplyOptions(True, False, True, True)


def test_options_fall_back_to_defaults(monkeypatch):
    assert plugin.Options.from_settings() == plugin.Options()  # nothing registered
    bn.Settings().register_group("kernel_callback_inventory", "x")
    bn.Settings().register_setting("kernel_callback_inventory.showReport", json.dumps(
        {"title": "t", "type": "string", "description": "d"}))
    assert plugin.Options.from_settings().show_report is True  # wrong type: default


def test_scan_command_end_to_end(registered):
    driver = Driver()
    bv = driver.bv
    task = registered["Scan Callbacks"]["action"](bv)
    assert task.completed and task.result is not None and task.applied.renamed > 0
    (view, title, markdown, plaintext) = bn.REPORTS[-1]
    assert view is bv and title == "Kernel Callback Inventory: driver.sys" and "## Registrations" in markdown
    assert registered["Show Last Report"]["is_valid"](bv) is True
    shown = registered["Show Last Report"]["action"](bv)
    assert shown.completed and bn.REPORTS[-1][2] == markdown
    assert any("registrations" in entry[1] and entry[0] == "info" for entry in bn.LOG)


def test_scan_without_report_and_empty_view(registered):
    bn.Settings().set_bool("kernel_callback_inventory.showReport", False)
    bn.STATE["ui"] = True
    task = plugin.scan_view(bn.BinaryView(b"\x00" * 16))
    assert task.completed and bn.REPORTS == []
    assert "No kernel callback registration" in bn.MESSAGES[-1][1]


def test_cancelled_scan_changes_nothing(registered, monkeypatch):
    driver = Driver()
    monkeypatch.setattr(plugin.ScanTask, "_cancelled", lambda self: True)
    task = plugin.scan_view(driver.bv)
    assert not task.completed and adapter.stored_state(driver.bv) is None
    assert driver.bv.get_function_at(driver.pre) is None
    assert any("cancelled" in entry[1] for entry in bn.LOG)


def test_show_report_without_a_scan(registered):
    task = plugin.show_last_report(bn.BinaryView(b""))
    assert not task.completed and any("run 'Kernel Callback Inventory > Scan Callbacks'" in e[1] for e in bn.LOG)


def test_export_json(registered, tmp_path):
    driver = Driver()
    plugin.scan_view(driver.bv)
    target = tmp_path / "out.json"
    bn.queue_response("get_save_filename_input", str(target).encode("utf-8"))
    task = registered["Export JSON..."]["action"](driver.bv)
    assert task.completed
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["format"] == "kernel-callback-inventory" and data["registrations"]
    assert b"\r" not in target.read_bytes()
    assert plugin.export_json(driver.bv) is None  # dialog cancelled


def test_export_without_a_scan(registered, tmp_path):
    task = plugin._launch(bn.BinaryView(b""), plugin.ExportTask(bn.BinaryView(b""), str(tmp_path / "x.json")))
    assert task is not None and not task.completed and not (tmp_path / "x.json").exists()


def test_remove_annotations_asks_in_the_ui(registered):
    driver = Driver()
    plugin.scan_view(driver.bv)
    bn.STATE["ui"] = True
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    assert plugin.remove_annotations_command(driver.bv) is None
    task = plugin.remove_annotations_command(driver.bv)
    assert task.completed and task.counts[0] > 0 and task.counts[2] > 0
    assert "Removed" in bn.MESSAGES[-1][1]


def test_one_task_per_view(registered, monkeypatch):
    driver = Driver()
    key = plugin._view_key(driver.bv)
    plugin._RUNNING.add(key)
    try:
        assert plugin.scan_view(driver.bv) is None
        assert any("already running" in entry[1] for entry in bn.LOG)
    finally:
        plugin._RUNNING.discard(key)
    assert plugin._view_key(object())[0] == "object"


def test_task_start_failure_releases_the_guard(monkeypatch):
    bv = bn.BinaryView(b"")
    monkeypatch.setattr(plugin.ScanTask, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin.scan_view(bv)
    assert plugin._view_key(bv) not in plugin._RUNNING


def test_task_failures_are_logged(monkeypatch):
    bn.STATE["ui"] = True
    monkeypatch.setattr(adapter, "scan", lambda *a, **k: 1 / 0)
    task = plugin.scan_view(bn.BinaryView(b""))
    assert not task.completed and any("ScanTask failed" in e[1] for e in bn.LOG)
    assert bn.MESSAGES[-1][3] == bn.MessageBoxIcon.ErrorIcon


def test_safe_wrappers(registered, monkeypatch):
    bn.STATE["ui"] = True
    monkeypatch.setattr(plugin, "_launch", lambda bv, task: 1 / 0)
    wrapped = plugin._safe(plugin.scan_view)
    assert wrapped(bn.BinaryView(b"")) is None and bn.MESSAGES[-1][3] == bn.MessageBoxIcon.ErrorIcon
    assert plugin._safe_check(lambda bv: 1 / 0)(None) is False


def test_view_names():
    bv = bn.BinaryView(b"", filename="C:\\drivers\\x.sys")
    assert plugin._view_name(bv) == "x.sys"
    bv.file.display_name = "shown.sys"
    assert plugin._title(bv) == "Kernel Callback Inventory: shown.sys"
    assert plugin._view_name(object()) == "view"


def test_cancel_during_apply_records_the_edits_and_shows_no_report(registered, monkeypatch):
    driver = Driver()
    original = adapter.apply_results

    def cancelled_apply(bv, result, options, cancelled=None):
        return original(bv, result, options, cancelled=lambda: True)

    monkeypatch.setattr(adapter, "apply_results", cancelled_apply)
    task = plugin.scan_view(driver.bv)
    assert not task.completed and bn.REPORTS == [] and task.applied.cancelled
    assert adapter.stored_state(driver.bv) is not None  # what was applied can still be removed
    assert any("applying was cancelled" in entry[1] and entry[0] == "warn" for entry in bn.LOG)


def test_cancelled_removal_tells_the_user(registered, monkeypatch):
    driver = Driver()
    plugin.scan_view(driver.bv)
    monkeypatch.setattr(plugin.RemoveTask, "_cancelled", lambda self: True)
    task = plugin._launch(driver.bv, plugin.RemoveTask(driver.bv))
    assert not task.completed and task.counts == (0, 0, 0)
    assert any("Removing annotations was cancelled" in entry[1] for entry in bn.LOG)
    assert adapter.stored_state(driver.bv)["comment_sites"]


def test_the_menu_check_reads_only_the_marker(monkeypatch):
    """The 'has a report' check runs on every menu redraw: it never loads the stored report."""
    driver = Driver()
    assert not plugin._has_report(driver.bv) and not plugin._has_report(None)
    plugin.scan_view(driver.bv)
    asked = []
    original = bn.BinaryView.query_metadata

    def counting(self, key):
        asked.append(key)
        return original(self, key)

    monkeypatch.setattr(bn.BinaryView, "query_metadata", counting)
    assert plugin._has_report(driver.bv) and asked == [adapter.MARKER_KEY]
    monkeypatch.setattr(bn.BinaryView, "query_metadata", lambda self, key: 1 / 0)
    assert not plugin._has_report(driver.bv)
    assert any(level == "debug" and "stored-state marker" in text for level, text, _l in bn.LOG)
    assert not adapter.has_stored_state(object())


def test_removal_problems_are_told(registered, monkeypatch):
    driver = Driver()
    plugin.scan_view(driver.bv)
    monkeypatch.setattr(bn.BinaryView, "undefine_user_symbol", lambda self, symbol: 1 / 0)
    task = plugin._launch(driver.bv, plugin.RemoveTask(driver.bv))
    assert task.completed and task.problems
    assert any(level == "warn" and "kept some of them for a later run" in text for level, text, _l in bn.LOG)
