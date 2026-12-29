"""FWPS_CALLOUT0 to 3 decoding."""

from __future__ import annotations

import pytest

from builders import Image, c, guid_bytes, ld, wfp_callout
from kernel_callback_inventory.core.errors import ParseError
from kernel_callback_inventory.core.wfp_decode import callout_flag_names, decode_wfp_callout

KEY = "{11111111-2222-3333-4455-66778899AABB}"


def test_literal_x64_layout():
    image = Image()
    t = image.text
    at = image.rdata
    image.put(at, guid_bytes(KEY) + bytes.fromhex("01000000 00000000"))
    image.put(at + 24, (t + 0x10).to_bytes(8, "little") + (t + 0x20).to_bytes(8, "little") +
              (t + 0x30).to_bytes(8, "little"))
    decoded = decode_wfp_callout(image.memory(), at, 0)
    assert decoded.key == KEY and decoded.flag_names == ["FWP_CALLOUT_FLAG_CONDITIONAL_ON_FLOW"]
    assert (decoded.classify.value, decoded.notify.value, decoded.flow_delete.value) == (t + 0x10, t + 0x20, t + 0x30)
    assert decoded.notes == []


@pytest.mark.parametrize("pointer_size", [8, 4])
@pytest.mark.parametrize("version", [0, 1, 2, 3])
def test_every_revision(pointer_size, version):
    image = Image(pointer_size)
    t = image.text
    wfp_callout(image, image.rdata, flags=0x30, classify=t + 1, notify=t + 2, flow_delete=0)
    decoded = decode_wfp_callout(image.memory(), image.rdata, version)
    assert decoded.version == version and decoded.key == KEY
    assert decoded.flag_names == ["FWP_CALLOUT_FLAG_ALLOW_RECLASSIFY", "0x20"]
    assert decoded.classify.value == t + 1 and decoded.notify.value == t + 2 and decoded.flow_delete.value == 0


def test_notes_and_errors():
    image = Image()
    wfp_callout(image, image.data_section, key="{00000000-0000-0000-0000-000000000000}")
    image.stores.append((image.data_section, 4, c(5)))
    decoded = decode_wfp_callout(image.memory(), image.data_section, 3)
    assert decoded.key is None
    assert any("classifyFn is NULL" in n for n in decoded.notes)
    assert any("all zero" in n for n in decoded.notes) and any("run time" in n for n in decoded.notes)
    with pytest.raises(ValueError):
        decode_wfp_callout(image.memory(), image.rdata, 4)
    with pytest.raises(ParseError):
        decode_wfp_callout(image.memory(), image.base + 0x7FF0, 0)
    assert callout_flag_names(0) == []


def test_flags_stored_from_an_unresolved_value_are_unresolved_not_zero():
    from builders import UNK, site
    from kernel_callback_inventory.core.inventory import analyze

    image = Image()
    at = image.rdata
    wfp_callout(image, at, flags=4, classify=image.text + 0x10)
    image.stores.append((at + 16, 4, ld(at + 0x800)))
    decoded = decode_wfp_callout(image.memory(), at, 0)
    assert decoded.flag_names == ["unresolved"] and not decoded.flags_resolved
    assert any("flags" in n and "shown as unresolved" in n for n in decoded.notes)
    result = analyze([site("FwpsCalloutRegister0", image.text, UNK, c(at), c(image.data_section))], image.memory())
    assert result.registrations[0].details["flags"] == ["unresolved"]
    clean = Image()
    wfp_callout(clean, clean.rdata, flags=4)
    assert decode_wfp_callout(clean.memory(), clean.rdata, 0).flags_resolved


def test_a_store_that_starts_before_the_callout_and_covers_its_key_is_used():
    """A 16-byte vector store at struct-8 covers the first half of calloutKey: it is not shown from static bytes."""
    image = Image()
    at = image.rdata + 0x100
    wfp_callout(image, at, key=KEY, classify=image.text + 0x10)
    image.stores.append((at - 8, 16, ld(image.data_section)))
    notes = decode_wfp_callout(image.memory(), at, 0)
    assert notes.key is None and any("calloutKey is set at run time" in n for n in notes.notes)


def test_newer_callout_flags_are_named():
    from kernel_callback_inventory.core.wfp_decode import callout_flag_names

    assert callout_flag_names(0x80) == ["FWP_CALLOUT_FLAG_ALLOW_L2_BATCH_CLASSIFY"]
    assert callout_flag_names(0x3C0) == ["FWP_CALLOUT_FLAG_ALLOW_RSC", "FWP_CALLOUT_FLAG_ALLOW_L2_BATCH_CLASSIFY",
                                         "FWP_CALLOUT_FLAG_ALLOW_USO", "FWP_CALLOUT_FLAG_ALLOW_URO"]
    assert callout_flag_names(0x1020) == ["0x1020"]  # reserved and unknown bits stay raw, never dropped
