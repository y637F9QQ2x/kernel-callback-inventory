"""Pairing registrations with unregistrations."""

from __future__ import annotations

from builders import UNK, c, ld, site
from kernel_callback_inventory.core.model import Registration, Unregistration
from kernel_callback_inventory.core.pairing import pair


def reg(api, group, *identities, resolved=True):
    return Registration(site(api, 0x1000), group, group, identities=list(identities), remove_flag_resolved=resolved)


def unreg(api, group, identity, address=0x2000):
    return Unregistration(site(api, address), group, identity)


def test_paired_by_slot_and_unregistration_marked():
    r = reg("FltRegisterFilter", "minifilter", ("load", 0x5000))
    u = unreg("FltUnregisterFilter", "minifilter", ("load", 0x5000))
    pair([r], [u])
    assert r.status == "paired" and r.paired_with == [0] and u.matched
    assert "FltUnregisterFilter at 0x2000" in r.status_reason


def test_unpaired_without_any_unregistration():
    r = reg("PsSetLoadImageNotifyRoutine", "image", ("const", 0x1400))
    pair([r], [unreg("ObUnRegisterCallbacks", "object", ("load", 1))])
    assert r.status == "unpaired" and "PsRemoveLoadImageNotifyRoutine" in r.status_reason


def test_unpaired_when_every_unregistration_names_something_else():
    r = reg("ObRegisterCallbacks", "object", ("load", 0x5000))
    u = unreg("ObUnRegisterCallbacks", "object", ("load", 0x6000))
    pair([r], [u])
    assert r.status == "unpaired" and not u.matched and "something else" in r.status_reason


def test_undetermined_cases():
    open_unreg = unreg("ObUnRegisterCallbacks", "object", None)
    r = reg("ObRegisterCallbacks", "object", ("load", 0x5000))
    pair([r], [open_unreg])
    assert r.status == "undetermined" and "ObUnRegisterCallbacks at 0x2000" in r.status_reason
    unresolved = reg("ObRegisterCallbacks", "object")
    pair([unresolved], [unreg("ObUnRegisterCallbacks", "object", ("load", 0x5000))])
    assert unresolved.status == "undetermined" and "not resolved" in unresolved.status_reason
    no_identity_no_unreg = reg("ObRegisterCallbacks", "object")
    pair([no_identity_no_unreg], [])
    assert no_identity_no_unreg.status == "unpaired"


def test_remove_flag_not_constant():
    flag_site = reg("PsSetCreateProcessNotifyRoutineEx", "process", ("const", 0x1400), resolved=False)
    plain = reg("PsSetCreateProcessNotifyRoutineEx", "process", ("const", 0x1400))
    other = reg("PsSetCreateProcessNotifyRoutineEx", "process", ("const", 0x1500))
    pair([flag_site, plain, other], [])
    assert flag_site.status == "undetermined" and "may itself be the unregistration" in flag_site.status_reason
    assert plain.status == "undetermined" and "Remove flag not constant" in plain.status_reason
    assert other.status == "unpaired"


def test_multiple_registrations_of_one_routine_share_the_removal():
    first = reg("PsSetCreateThreadNotifyRoutine", "thread", ("const", 0x1400))
    second = reg("PsSetCreateThreadNotifyRoutineEx", "thread", ("const", 0x1400))
    u = unreg("PsRemoveCreateThreadNotifyRoutine", "thread", ("const", 0x1400))
    pair([first, second], [u])
    assert first.status == second.status == "paired"


def test_wfp_matches_by_key():
    r = reg("FwpsCalloutRegister3", "wfp", ("load", 0x5000), ("guid", "{K}"))
    u = unreg("FwpsCalloutUnregisterByKey0", "wfp", ("guid", "{K}"))
    pair([r], [u])
    assert r.status == "paired"
    assert c(1).kind == "const" and ld(1).kind == "load"


def test_process_removal_through_another_variant_is_noted():
    r = reg("PsSetCreateProcessNotifyRoutineEx", "process", ("const", 0x1400))
    same = reg("PsSetCreateProcessNotifyRoutine", "process", ("const", 0x1500))
    other = unreg("PsSetCreateProcessNotifyRoutine", "process", ("const", 0x1400))
    plain = unreg("PsSetCreateProcessNotifyRoutine", "process", ("const", 0x1500), address=0x3000)
    pair([r, same], [other, plain])
    # The kernel removes a routine only through the variant that registered it (STATUS_PROCEDURE_NOT_FOUND).
    assert r.status == "unpaired" and "a different variant" in r.notes[0] and r.paired_with == []
    assert "another variant does not remove it" in r.status_reason and not other.matched
    assert same.status == "paired" and same.notes == [] and plain.matched


def test_pairing_is_indexed_and_reasons_are_bounded():
    from kernel_callback_inventory.core import pairing

    count = 20_000  # quadratic pairing took minutes at this size; the index keeps it linear
    flags = [reg("PsSetCreateProcessNotifyRoutine", "process", ("const", 0x1000 + i), resolved=False)
             for i in range(count)]
    plain = [reg("PsSetCreateProcessNotifyRoutine", "process", ("const", 0x1000 + i)) for i in range(count)]
    anonymous = reg("PsSetCreateProcessNotifyRoutine", "process")
    opens = [unreg("ObUnRegisterCallbacks", "object", None, 0x3000 + i) for i in range(30)]
    ob = reg("ObRegisterCallbacks", "object", ("load", 0x5000))
    assert pair(flags + plain + [anonymous, ob], opens) is True
    assert all(r.status == "undetermined" and "Remove flag not constant" in r.status_reason for r in plain)
    assert plain[7].status_reason.count("Remove flag not constant") == 1  # only its own routine
    assert f"and {count - pairing.LISTED} more" in anonymous.status_reason
    assert anonymous.status_reason.count(" at 0x") == pairing.LISTED
    assert f"and {30 - pairing.LISTED} more" in ob.status_reason


def test_pairing_with_several_identities_and_cancellation():
    flag = reg("KeRegisterBugCheckCallback", "bugcheck", ("const", 1), ("load", 2), resolved=False)
    anonymous_flag = reg("KeRegisterBugCheckCallback", "bugcheck", resolved=False)
    r = reg("KeRegisterBugCheckCallback", "bugcheck", ("const", 1), ("load", 2))
    pair([flag, anonymous_flag, r], [])
    assert r.status == "undetermined" and r.status_reason.count("Remove flag not constant") == 2
    u = unreg("KeDeregisterBugCheckCallback", "bugcheck", ("const", 1))
    v = unreg("KeDeregisterBugCheckCallback", "bugcheck", ("load", 2), 0x2100)
    r = reg("KeRegisterBugCheckCallback", "bugcheck", ("const", 1), ("load", 2))
    pair([r], [u, v])
    assert r.status == "paired" and r.paired_with == [0, 1]
    late = reg("ObRegisterCallbacks", "object", ("load", 1))
    assert pair([late], [], cancelled=lambda: True) is False
    assert late.status == "undetermined" and "cancelled" in late.status_reason


def test_routine_identities_of_different_kinds_are_undetermined():
    """A constant routine and a routine loaded from a global cannot be compared: undetermined, not unpaired."""
    from kernel_callback_inventory.core.inventory import analyze

    mixed = analyze([site("PsSetLoadImageNotifyRoutine", 0x140001100, c(0x140001500)),
                     site("PsRemoveLoadImageNotifyRoutine", 0x140001200, ld(0x140005000))])
    (r,) = mixed.registrations
    assert r.status == "undetermined" and "cannot be compared" in r.status_reason
    assert "a value loaded from a global" in r.status_reason and not mixed.unregistrations[0].matched
    loaded = analyze([site("PsSetCreateThreadNotifyRoutine", 0x140001100, ld(0x140005000)),
                      site("PsRemoveCreateThreadNotifyRoutine", 0x140001200, ld(0x140005000))])
    (r,) = loaded.registrations
    assert r.status == "paired" and loaded.unregistrations[0].matched
    assert any("argument is [0x140005000]" in u for u in r.unresolved)  # the routine itself is still unresolved
    other = analyze([site("PsSetCreateThreadNotifyRoutine", 0x140001100, ld(0x140005000)),
                     site("PsRemoveCreateThreadNotifyRoutine", 0x140001200, ld(0x140005008))])
    assert other.registrations[0].status == "unpaired"
    process = analyze([site("PsSetCreateProcessNotifyRoutine", 0x140001100, ld(0x140005000), c(0)),
                       site("PsSetCreateProcessNotifyRoutine", 0x140001200, ld(0x140005000), c(1))])
    assert process.registrations[0].status == "paired"


def test_wfp_key_only_unregistration_cannot_be_compared_with_an_id_only_registration():
    r = reg("FwpsCalloutRegister3", "wfp", ("load", 0x5000))
    u = unreg("FwpsCalloutUnregisterByKey0", "wfp", ("guid", "{K}"))
    pair([r], [u])
    assert r.status == "undetermined" and "a callout key" in r.status_reason


def test_cross_variant_removal_is_not_a_pairing_issue_repro():
    """The inspection repro: Ex registration removed through the plain variant stays registered."""
    from kernel_callback_inventory.core.inventory import analyze

    result = analyze([site("PsSetCreateProcessNotifyRoutineEx", 0x140001100, c(0x140001500), c(0)),
                      site("PsSetCreateProcessNotifyRoutine", 0x140001200, c(0x140001500), c(1))])
    (r,) = result.registrations
    assert r.status == "unpaired" and r.paired_with == [] and not result.unregistrations[0].matched
    assert "PsSetCreateProcessNotifyRoutineEx (Remove = TRUE)" in r.status_reason
    assert "another variant does not remove it" in r.status_reason
    assert any("only removes a routine through the variant that registered it" in n for n in r.notes)
    flag = analyze([site("PsSetCreateProcessNotifyRoutineEx", 0x140001100, c(0x140001500), c(0)),
                    site("PsSetCreateProcessNotifyRoutine", 0x140001200, c(0x140001500), UNK)])
    assert flag.registrations[0].status == "unpaired"  # another variant's Remove flag cannot undo it
    ex2 = analyze([site("PsSetCreateProcessNotifyRoutineEx2", 0x140001100, c(0), c(0x140001500), c(0)),
                   site("PsSetCreateProcessNotifyRoutineEx2", 0x140001200, c(0), c(0x140001500), c(1))])
    assert ex2.registrations[0].status == "paired"
