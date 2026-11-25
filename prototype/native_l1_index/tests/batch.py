# SPDX-License-Identifier: Apache-2.0
"""Encode and decode the batch format described in ``interface.py``."""

# Standard
import sys

# Third Party
from conftest import HASH_LEN
from interface import Status


def hashes(*ids: int) -> bytes:
    """Chunk hashes for keys ``ids``: each id as a ``HASH_LEN``-byte value."""
    return b"".join(i.to_bytes(HASH_LEN, "big") for i in ids)


def hash_range(start: int, stop: int) -> bytes:
    """Chunk hashes for keys ``start .. stop - 1``."""
    return hashes(*range(start, stop))


def handles(*values: int) -> bytes:
    """Native-endian ``uint64`` handles."""
    return b"".join(v.to_bytes(8, sys.byteorder) for v in values)


def statuses(raw: bytes) -> list[Status]:
    """Decode status bytes."""
    return [Status(b) for b in raw]


def handle_list(raw: bytes) -> list[int]:
    """Decode handle bytes."""
    return list(memoryview(raw).cast("Q"))
