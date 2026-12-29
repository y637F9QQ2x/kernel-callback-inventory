"""Bounds-checked little/big-endian integer reads over a memoryview."""

from __future__ import annotations

from typing import Union

from .errors import ParseError

__all__ = ["ByteReader"]

BytesLike = Union[bytes, bytearray, memoryview]


class ByteReader:
    """Read fixed-width integers at offsets of a byte buffer.

    Every read is bounds-checked; a read outside the buffer raises
    :class:`ParseError` naming ``where`` and the offset.  ``base`` is the virtual
    address of offset 0 and only appears in error messages.
    """

    __slots__ = ("_view", "little", "base", "where")

    def __init__(self, data: BytesLike, *, little: bool = True, base: int = 0, where: str = "buffer") -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("ByteReader needs bytes, bytearray or memoryview")
        self._view = memoryview(data).cast("B") if isinstance(data, memoryview) else memoryview(data)
        self.little = bool(little)
        self.base = int(base)
        self.where = where

    def __len__(self) -> int:
        return len(self._view)

    def _check(self, offset: int, width: int) -> None:
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0 or width < 0 or \
                offset + width > len(self._view):
            raise ParseError(f"read of {width} bytes at offset {offset} is outside the {len(self._view)}-byte data",
                             f"{self.where}@{self.base + (offset if isinstance(offset, int) else 0):#x}")

    def bytes(self, offset: int, width: int) -> bytes:
        self._check(offset, width)
        return self._view[offset:offset + width].tobytes()

    def uint(self, offset: int, width: int) -> int:
        if width not in (1, 2, 4, 8):
            raise ValueError(f"unsupported integer width {width}")
        return int.from_bytes(self.bytes(offset, width), "little" if self.little else "big")

    def u8(self, offset: int) -> int:
        return self.uint(offset, 1)

    def u16(self, offset: int) -> int:
        return self.uint(offset, 2)

    def u32(self, offset: int) -> int:
        return self.uint(offset, 4)

    def u64(self, offset: int) -> int:
        return self.uint(offset, 8)
