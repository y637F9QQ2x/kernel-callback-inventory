"""Seeded mutation fuzzing of every decoder and of the analysis.

Each parser runs at least 2000 mutations (bit flips, truncation, inflated count
and length fields).  The only exceptions allowed are the core's ParseError family;
outputs must stay within the documented caps.  No clock is asserted unless
KERNEL_CALLBACK_INVENTORY_PERF is set.
"""

from __future__ import annotations

import os
import random
import time

import pytest

from builders import STACK, UNK, Image, c, flt_registration, ld, ob_registration, site, wfp_callout
from kernel_callback_inventory.core.errors import ParseError
from kernel_callback_inventory.core.flt_decode import MAX_FLT_CONTEXTS, MAX_FLT_OPERATIONS, decode_flt_registration
from kernel_callback_inventory.core.inventory import analyze
from kernel_callback_inventory.core.memory import Memory
from kernel_callback_inventory.core.model import ArgValue
from kernel_callback_inventory.core.ntstructs import (MAX_STRING_BYTES, read_object_attributes_name,
                                                      read_unicode_string, read_utf16_z)
from kernel_callback_inventory.core.ob_decode import MAX_OB_OPERATIONS, decode_ob_registration
from kernel_callback_inventory.core.wfp_decode import decode_wfp_callout

ITERATIONS = 2000
PERF = os.environ.get("KERNEL_CALLBACK_INVENTORY_PERF")
#: Opt-in wall-clock budget per parser (seconds), checked only with KERNEL_CALLBACK_INVENTORY_PERF.
BUDGET = 30.0
IMAGE_SIZE = 0x4000


def _seed_image(pointer_size: int) -> Image:
    image = Image(pointer_size, size=IMAGE_SIZE)
    t = image.text
    flt_registration(image, image.rdata, callbacks={"flt_unload": t + 0x10, "flt_instance_setup": t + 0x20},
                     operations=[(0, 1, t + 0x30, t + 0x40), (0xFF, 0, t + 0x50, 0), (3, 2, 0, t + 0x60)],
                     contexts=[(2, 0, t + 0x70, 0x40, b"Fuzz", 0, 0), (4, 0, 0, 0x20, b"Fz02", t + 0x80, t + 0x90)])
    ob_registration(image, image.rdata + 0x800, operations=[(image.rdata + 0xF00, 3, t + 0xA0, t + 0xB0),
                                                            (image.rdata + 0xF08, 1, t + 0xC0, 0)])
    wfp_callout(image, image.rdata + 0xC00, classify=t + 0xD0, notify=t + 0xE0, flow_delete=t + 0xF0)
    attributes = image.rdata + 0xD00
    image.u32(attributes, 48 if pointer_size == 8 else 24)
    image.ptr(attributes + (16 if pointer_size == 8 else 8), image.rdata + 0xE00)
    image.unicode_string(image.rdata + 0xE00, "\\Callback\\PowerState", image.rdata + 0xE40)
    return image


def _mutate(rng: random.Random, seed: Image, region: range, pointer_size: int) -> Image:
    image = Image(pointer_size, base=seed.base, size=IMAGE_SIZE)
    image.data[:] = seed.data
    for _ in range(rng.randint(1, 8)):
        choice = rng.random()
        offset = rng.choice(region) - image.base
        if choice < 0.5:
            image.data[offset] ^= 1 << rng.randrange(8)
        elif choice < 0.8:
            width = rng.choice((2, 4, pointer_size))
            value = rng.choice((0, 0xFFFF, 0x7FFF, (1 << (8 * width)) - 1, rng.getrandbits(8 * width)))
            image.data[offset:offset + width] = value.to_bytes(width, "little")[:len(image.data) - offset]
        else:
            # A plausible pointer into the image, so the decoder follows it somewhere else.
            target = image.base + rng.randrange(IMAGE_SIZE)
            width = pointer_size
            image.data[offset:offset + width] = target.to_bytes(width, "little")[:len(image.data) - offset]
    if rng.random() < 0.2:
        cut = rng.randrange(0x3000, IMAGE_SIZE)
        image.data[cut:] = bytes(IMAGE_SIZE - cut)
        image.data = image.data[:cut]
    return image


def _run(name, pointer_size, decode, region_start, region_length, check):
    rng = random.Random(f"{name}-{pointer_size}")
    seed = _seed_image(pointer_size)
    region = range(seed.rdata + region_start, seed.rdata + region_start + region_length)
    outcomes = {"ok": 0, "error": 0}
    started = time.perf_counter()
    for _ in range(ITERATIONS):
        image = _mutate(rng, seed, region, pointer_size)
        memory = image.memory()
        try:
            result = decode(memory, image)
        except ParseError:
            outcomes["error"] += 1
            continue
        outcomes["ok"] += 1
        check(result)
        assert memory.bytes_read <= 64 * 1024 * 1024
    elapsed = time.perf_counter() - started
    assert outcomes["ok"] + outcomes["error"] == ITERATIONS
    assert outcomes["ok"] > 0  # the mutations do not only produce garbage
    if PERF:
        assert elapsed < BUDGET, f"{name}: {elapsed:.1f}s"


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_fuzz_flt_registration(pointer_size):
    def check(result):
        assert len(result.operations) <= MAX_FLT_OPERATIONS and len(result.contexts) <= MAX_FLT_CONTEXTS

    _run("flt", pointer_size, lambda memory, image: decode_flt_registration(memory, image.rdata), 0, 0x800, check)


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_fuzz_ob_registration(pointer_size):
    def check(result):
        assert len(result.operations) <= MAX_OB_OPERATIONS
        assert result.altitude is None or len(result.altitude) <= MAX_STRING_BYTES

    names = {}.get
    _run("ob", pointer_size, lambda memory, image: decode_ob_registration(memory, image.rdata + 0x800, names),
         0x800, 0x200, check)


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_fuzz_wfp_callout(pointer_size):
    def check(result):
        assert result.key is None or len(result.key) == 38

    _run("wfp", pointer_size, lambda memory, image: decode_wfp_callout(memory, image.rdata + 0xC00, 3),
         0xC00, 0x40, check)


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_fuzz_strings(pointer_size):
    def decode(memory, image):
        texts = [read_object_attributes_name(memory, image.rdata + 0xD00)]
        try:
            texts.append(read_unicode_string(memory, image.rdata + 0xE00))
            texts.append(read_utf16_z(memory, image.rdata + 0xE40))
        except ParseError:
            pass
        return texts

    def check(texts):
        assert all(len(text) <= MAX_STRING_BYTES for text in texts)

    _run("strings", pointer_size, decode, 0xD00, 0x180, check)


ARG_POOL = (UNK, STACK, ArgValue("const", 0), ArgValue("const", 1), ArgValue("load", 0x10))


def test_fuzz_analysis_with_random_sites():
    rng = random.Random("analysis")
    seed = _seed_image(8)
    from kernel_callback_inventory.core.api_table import api_names

    names = api_names()
    pool = ARG_POOL + (c(seed.rdata), c(seed.rdata + 0x800), c(seed.rdata + 0xC00), c(seed.rdata + 0xD00),
                       ld(seed.data_section), c(seed.data_section), c(seed.base + 0x7FFF))
    for _ in range(ITERATIONS):
        image = _mutate(rng, seed, range(seed.rdata, seed.rdata + 0x1000), 8)
        sites = [site(rng.choice(names), rng.randrange(1, 1 << 20),
                      *[rng.choice(pool) for _ in range(rng.randrange(7))],
                      start=rng.choice((0x1000, 0x2000)), result_slot=rng.choice((None, seed.data_section)))
                 for _ in range(rng.randrange(1, 6))]
        result = analyze(sites, image.memory())
        assert len(result.registrations) + len(result.unregistrations) <= len(sites)
        for registration in result.registrations:
            assert registration.status in ("paired", "unpaired", "undetermined")
            assert len(registration.callbacks) <= 2 * MAX_FLT_OPERATIONS + 3 * MAX_FLT_CONTEXTS + 16


def test_fuzz_memory_with_hostile_reader():
    rng = random.Random("reader")
    for _ in range(ITERATIONS):
        mode = rng.randrange(4)

        def read(address, length, mode=mode):
            if mode == 0:
                return bytes(rng.randrange(length + 1))
            if mode == 1:
                return None
            if mode == 2:
                raise ValueError("unreadable")
            return bytes(length + 3)

        memory = Memory(read, pointer_size=rng.choice((4, 8)))
        try:
            decode_flt_registration(memory, 0x1000)
        except ParseError:
            pass


#: Stored constants: over-wide (wider than any field or store), negative, an image address and small values.
_STORED = (lambda rng, base: c((1 << rng.choice((64, 65, 72, 128))) + rng.getrandbits(64)), lambda rng, base: c(-1),
           lambda rng, base: c(base + rng.randrange(0x4000)), lambda rng, base: c(rng.choice((0, 1, 0x80, 0xFFFF))),
           lambda rng, base: UNK, lambda rng, base: ld(base + 0x5000), lambda rng, base: STACK)


@pytest.mark.parametrize("pointer_size", [8, 4])
def test_fuzz_analysis_with_random_run_time_stores(pointer_size):
    """Random run-time stores (any width, over-wide and negative constants) into every decoded structure: the
    analysis always completes with no internal error, and every shown integer fits its field."""
    rng = random.Random(f"stores-{pointer_size}")
    seed = _seed_image(pointer_size)
    r = seed.rdata
    sites = [site("FltRegisterFilter", 0x10, UNK, c(r), c(seed.data_section)),
             site("ObRegisterCallbacks", 0x20, c(r + 0x800), c(seed.data_section + 8)),
             site("FwpsCalloutRegister3", 0x30, UNK, c(r + 0xC00), c(seed.data_section + 16)),
             site("ExCreateCallback", 0x40, c(seed.data_section + 24), c(r + 0xD00), c(0), c(1))]
    regions = [(r, 0x700), (r + 0x800, 0x140), (r + 0xC00, 0x30), (r + 0xD00, 0x180)]
    for _ in range(ITERATIONS):
        image = _mutate(rng, seed, range(r, r + 0x1000), pointer_size) if rng.random() < 0.3 else seed
        stores = []
        for _store in range(rng.randrange(1, 6)):
            start, length = rng.choice(regions)
            stores.append((start + rng.randrange(length), rng.choice((1, 2, 4, 8, 16, 32)),
                           rng.choice(_STORED)(rng, image.base)))
        memory = Memory(image.read, pointer_size=pointer_size,
                        stores=lambda a, n, stores=stores: [s for s in stores if a <= s[0] < a + n],
                        writable=rng.choice((None, lambda a: True, lambda a: False)))
        result = analyze(sites, memory)
        assert not any("internal error" in w for w in result.warnings), (stores, result.warnings)
        for registration in result.registrations:
            details = registration.details
            if isinstance(details.get("OperationRegistrationCount"), int):
                assert 0 <= details["OperationRegistrationCount"] <= 0xFFFF
            if isinstance(details.get("Version"), str) and details["Version"].startswith("0x"):
                assert int(details["Version"], 16) <= 0xFFFF
            for context in details.get("Contexts", ()):
                assert context["PoolTag"] == "unresolved" or len(context["PoolTag"]) == 4
            for callback in registration.callbacks:
                assert 0 <= callback.address < 1 << (8 * pointer_size)
