"""Function name and prototype planning."""

from __future__ import annotations

from builders import site
from kernel_callback_inventory.core.model import CallbackRef, Inventory, Registration
from kernel_callback_inventory.core.naming import (MIXED_STEM, UNREADABLE_NAME, UNREADABLE_NOTE, is_default_name,
                                                   plan_functions, stem_for)


def inventory_with(*callbacks):
    reg = Registration(site("FltRegisterFilter", 0x10), "minifilter", "minifilter",
                       callbacks=[CallbackRef(role, address, detail) for role, address, detail in callbacks])
    return Inventory(registrations=[reg])


def test_stems():
    assert stem_for("process_notify") == "ProcessNotify"
    assert stem_for("flt_pre", "IRP_MJ_CREATE") == "FltPreCreate"
    assert stem_for("flt_post", "IRP_MJ_SET_INFORMATION") == "FltPostSetInformation"
    assert stem_for("flt_pre", "IRP_MJ_0x50") == "FltPreOperation"
    assert stem_for("flt_pre", "") == "FltPreOperation"


def test_default_name_detection():
    assert is_default_name(None, 0x10) and is_default_name("", 0x10) and is_default_name("sub_1400012a0", 0x10)
    assert is_default_name("ProcessNotify_1400012A0", 0x1400012A0)
    assert is_default_name("FltPreCreate_10", 0x10) and is_default_name("KernelCallback_10", 0x10)
    assert not is_default_name("ProcessNotify_1400012A0", 0x10)
    assert not is_default_name("MyProcessNotify", 0x10) and not is_default_name("Unknown_10", 0x10)
    assert not is_default_name("DriverEntry", 0x10)


def test_plans_rename_default_named_functions_only():
    inventory = inventory_with(("flt_pre", 0x100, "IRP_MJ_CREATE"), ("flt_pre", 0x100, "IRP_MJ_READ"),
                               ("flt_post", 0x200, "IRP_MJ_CREATE"), ("flt_unload", 0x300, ""),
                               ("flt_instance_setup", 0x400, ""))
    names = {0x100: "sub_100", 0x200: "FltPostCreate_200", 0x300: "MyUnload", 0x400: None}
    plans = {p.address: p for p in plan_functions(inventory, names.get)}
    assert plans[0x100].new_name == "FltPreOperation_100" and plans[0x100].prototype_role == "flt_pre"
    assert plans[0x200].new_name is None and plans[0x200].default_named  # already the name we would give
    assert plans[0x300].new_name is None and not plans[0x300].default_named
    assert plans[0x300].notes == ["kept the existing name MyUnload"]
    assert plans[0x400].new_name == "InstanceSetup_400"


def test_mixed_roles():
    inventory = inventory_with(("flt_pre", 0x100, "IRP_MJ_CREATE"), ("flt_post", 0x100, "IRP_MJ_CREATE"),
                               ("wfp_classify0", 0x200, ""), ("wfp_classify3", 0x200, ""),
                               ("flt_post", 0x300, "IRP_MJ_CREATE"), ("flt_post", 0x300, "IRP_MJ_READ"))

    plans = {p.address: p for p in plan_functions(inventory, lambda address: None)}
    assert plans[0x100].new_name == f"{MIXED_STEM}_100" and plans[0x100].prototype_role is None
    assert "different prototypes" in plans[0x100].notes[0]
    assert plans[0x200].new_name == "WfpClassify_200" and plans[0x200].prototype_role is None
    assert plans[0x300].new_name == "FltPostOperation_300" and plans[0x300].prototype_role == "flt_post"


def test_a_name_that_cannot_be_read_is_never_replaced():
    """A raising ``name_of`` (or the adapter's unreadable marker) keeps the function's name and type as they are."""
    inventory = inventory_with(("flt_pre", 0x100, "IRP_MJ_CREATE"), ("flt_unload", 0x200, ""),
                               ("process_notify", 0x300, ""))

    def broken(address):
        raise RuntimeError("no name")

    for name_of in (broken, lambda address: 1 / 0, lambda address: UNREADABLE_NAME):
        plans = plan_functions(inventory, name_of)
        assert len(plans) == 3
        for plan in plans:
            assert plan.new_name is None and not plan.default_named, plan
            assert plan.current_name == UNREADABLE_NAME and plan.notes[0] == UNREADABLE_NOTE
    assert not is_default_name(UNREADABLE_NAME, 0x100)
