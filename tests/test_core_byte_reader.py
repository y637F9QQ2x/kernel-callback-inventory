"""ByteReader: bounds-checked integer reads."""

from __future__ import annotations

import pytest

from kernel_callback_inventory.core.byte_reader import ByteReader
from kernel_callback_inventory.core.errors import ParseError


def test_little_and_big_endian_reads():
    data = bytes(range(16))
    little = ByteReader(data)
    big = ByteReader(data, little=False)
    assert little.u8(1) == 1 and little.u16(0) == 0x0100 and little.u32(0) == 0x03020100
    assert little.u64(8) == 0x0F0E0D0C0B0A0908
    assert big.u16(0) == 0x0001 and big.u32(4) == 0x04050607
    assert little.bytes(2, 3) == b"\x02\x03\x04" and len(little) == 16


def test_memoryview_input_is_accepted():
    reader = ByteReader(memoryview(bytearray(b"\x01\x00")))
    assert reader.u16(0) == 1


@pytest.mark.parametrize("offset, width", [(15, 2), (16, 1), (-1, 1), (0, 17)])
def test_out_of_bounds_reads_raise_parse_error(offset, width):
    reader = ByteReader(bytes(16), base=0x1000, where="thing")
    with pytest.raises(ParseError) as info:
        reader.bytes(offset, width)
    assert "thing@" in str(info.value)


def test_non_integer_offsets_raise_parse_error():
    reader = ByteReader(bytes(4))
    with pytest.raises(ParseError):
        reader.bytes(True, 1)
    with pytest.raises(ParseError):
        reader.bytes("1", 1)  # type: ignore[arg-type]


def test_invalid_arguments():
    with pytest.raises(TypeError):
        ByteReader("text")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ByteReader(bytes(8)).uint(0, 3)
