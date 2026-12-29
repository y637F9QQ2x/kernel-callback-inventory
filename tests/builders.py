"""Synthetic driver images and call sites for the tests (no real binaries are used)."""

from __future__ import annotations

import uuid
from typing import Dict, Iterable, List, Optional, Tuple

from kernel_callback_inventory.core.memory import Memory
from kernel_callback_inventory.core.model import ArgValue, CallSite

BASE64 = 0x140000000
BASE32 = 0x10000


def guid_bytes(text: str) -> bytes:
    """The in-memory (little-endian) bytes of a GUID string."""
    return uuid.UUID(text.strip("{}")).bytes_le


class Image:
    """A flat little-endian image: ``.text`` at +0x1000, ``.rdata`` at +0x3000, ``.data`` at +0x5000."""

    def __init__(self, pointer_size: int = 8, base: Optional[int] = None, size: int = 0x8000,
                 little: bool = True) -> None:
        self.pointer_size = pointer_size
        self.base = base if base is not None else (BASE64 if pointer_size == 8 else BASE32)
        self.data = bytearray(size)
        self.little = little
        self.stores: List[Tuple[int, int, ArgValue]] = []

    @property
    def text(self) -> int:
        return self.base + 0x1000

    @property
    def rdata(self) -> int:
        return self.base + 0x3000

    @property
    def data_section(self) -> int:
        return self.base + 0x5000

    def put(self, address: int, raw: bytes) -> None:
        offset = address - self.base
        assert 0 <= offset and offset + len(raw) <= len(self.data), hex(address)
        self.data[offset:offset + len(raw)] = raw

    def uint(self, address: int, value: int, width: int) -> None:
        self.put(address, value.to_bytes(width, "little" if self.little else "big"))

    def u16(self, address: int, value: int) -> None:
        self.uint(address, value, 2)

    def u32(self, address: int, value: int) -> None:
        self.uint(address, value, 4)

    def ptr(self, address: int, value: int) -> None:
        self.uint(address, value, self.pointer_size)

    def utf16z(self, address: int, text: str) -> None:
        self.put(address, text.encode("utf-16-le") + b"\x00\x00")

    def unicode_string(self, address: int, text: str, buffer: int) -> None:
        self.utf16z(buffer, text)
        size = len(text.encode("utf-16-le"))
        self.u16(address, size)
        self.u16(address + 2, size + 2)
        self.ptr(address + (8 if self.pointer_size == 8 else 4), buffer)

    def read(self, address: int, length: int) -> bytes:
        offset = address - self.base
        if offset < 0 or offset >= len(self.data):
            return b""
        return bytes(self.data[offset:offset + length])

    def memory(self, **kwargs) -> Memory:
        stores = lambda address, length: [s for s in self.stores if address <= s[0] < address + length]  # noqa: E731
        return Memory(self.read, pointer_size=self.pointer_size, little=self.little, stores=stores, **kwargs)


# structures


def ob_registration(image: Image, address: int, *, altitude: str = "321000", count: Optional[int] = None,
                    operations: Iterable[Tuple[int, int, int, int]] = (), context: int = 0,
                    version: int = 0x0100, ops_address: Optional[int] = None) -> int:
    """Write an OB_CALLBACK_REGISTRATION; ``operations`` holds (object type ptr, mask, pre, post)."""
    wide = image.pointer_size == 8
    operations = list(operations)
    ops_address = ops_address if ops_address is not None else address + 0x100
    image.u16(address, version)
    image.u16(address + 2, len(operations) if count is None else count)
    image.unicode_string(address + (8 if wide else 4), altitude, address + 0x80)
    image.ptr(address + (24 if wide else 12), context)
    image.ptr(address + (32 if wide else 16), ops_address if operations or ops_address else 0)
    entry = 32 if wide else 16
    for index, (object_type, mask, pre, post) in enumerate(operations):
        at = ops_address + index * entry
        image.ptr(at, object_type)
        image.u32(at + (8 if wide else 4), mask)
        image.ptr(at + (16 if wide else 8), pre)
        image.ptr(at + (24 if wide else 12), post)
    return address


def flt_registration(image: Image, address: int, *, version: int = 0x0203, size: Optional[int] = None,
                     flags: int = 0, callbacks: Optional[Dict[str, int]] = None,
                     operations: Iterable[Tuple[int, int, int, int]] = (), terminate: bool = True,
                     contexts: Iterable[Tuple[int, int, int, int, bytes, int, int]] = (),
                     ops_address: Optional[int] = None, ctx_address: Optional[int] = None) -> int:
    """Write an FLT_REGISTRATION; ``operations`` holds (major, flags, pre, post); ``contexts`` holds
    (type, flags, cleanup, size, pool tag, allocate, free)."""
    from kernel_callback_inventory.core.flt_decode import FLT_CALLBACK_FIELDS

    wide = image.pointer_size == 8
    sizes = {0x0200: (88, 48), 0x0201: (104, 56), 0x0202: (112, 60), 0x0203: (112, 60)}
    expected = sizes.get(version, (112, 60))[0 if wide else 1]
    image.u16(address, expected if size is None else size)
    image.u16(address + 2, version)
    image.u32(address + 4, flags)
    operations = list(operations)
    contexts = list(contexts)
    ops_address = ops_address if ops_address is not None else (address + 0x100 if operations or terminate else 0)
    ctx_address = ctx_address if ctx_address is not None else (address + 0x600 if contexts else 0)
    image.ptr(address + 8, ctx_address)
    image.ptr(address + (16 if wide else 12), ops_address)
    for role_name, _name, off64, off32, _since in FLT_CALLBACK_FIELDS:
        if callbacks and role_name in callbacks:
            image.ptr(address + (off64 if wide else off32), callbacks[role_name])
    entry = 32 if wide else 20
    for index, (major, op_flags, pre, post) in enumerate(operations):
        at = ops_address + index * entry
        image.put(at, bytes([major]))
        image.u32(at + 4, op_flags)
        image.ptr(at + 8, pre)
        image.ptr(at + (16 if wide else 12), post)
    if ops_address and terminate:
        image.put(ops_address + len(operations) * entry, bytes([0x80]))
    ctx_entry = 56 if wide else 28
    for index, (ctx_type, ctx_flags, cleanup, ctx_size, tag, allocate, free) in enumerate(contexts):
        at = ctx_address + index * ctx_entry
        image.u16(at, ctx_type)
        image.u16(at + 2, ctx_flags)
        image.ptr(at + (8 if wide else 4), cleanup)
        image.ptr(at + (16 if wide else 8), ctx_size)
        image.put(at + (24 if wide else 12), tag)
        image.ptr(at + (32 if wide else 16), allocate)
        image.ptr(at + (40 if wide else 20), free)
    if ctx_address:
        image.u16(ctx_address + len(contexts) * ctx_entry, 0xFFFF)
    return address


def wfp_callout(image: Image, address: int, *, key: str = "{11111111-2222-3333-4455-66778899AABB}",
                flags: int = 0, classify: int = 0, notify: int = 0, flow_delete: int = 0) -> int:
    wide = image.pointer_size == 8
    image.put(address, guid_bytes(key))
    image.u32(address + 16, flags)
    image.ptr(address + (24 if wide else 20), classify)
    image.ptr(address + (32 if wide else 24), notify)
    image.ptr(address + (40 if wide else 28), flow_delete)
    return address


# call sites


def c(value: int) -> ArgValue:
    return ArgValue("const", value)


def ld(address: int) -> ArgValue:
    return ArgValue("load", address)


STACK = ArgValue("stack", 0)
UNK = ArgValue("unknown", 0)


def site(api: str, address: int, *args: ArgValue, function: str = "DriverEntry", start: int = 0x140001000,
         result_slot: Optional[int] = None) -> CallSite:
    return CallSite(api=api, address=address, function=function, function_start=start, args=tuple(args),
                    result_slot=result_slot)
