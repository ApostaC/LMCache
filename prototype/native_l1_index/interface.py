# SPDX-License-Identifier: Apache-2.0
"""Shared contract for the native L1 index prototype (Rust vs C++).

Both native modules expose a class ``L1Index`` that satisfies
:class:`L1IndexProtocol`:

- C++ (pybind11): ``lmcache_l1_index_cpp.L1Index``
- Rust (PyO3):    ``lmcache_l1_index_rs.L1Index``

The index is the per-key state table of an L1 cache: which keys are staged
(being written), which are resident (readable), how many read locks each
holds, and the least-recently-used order of the resident keys. It owns no
memory. Each object is represented by an opaque 64-bit ``handle`` that the
caller supplies at ``reserve_write`` and gets back on read and eviction.

Batch encoding (identical for every batch method):

- ``prefix_id``: the id returned by ``intern_prefix`` for the part of the key
  that is shared by a whole request (model name, cache salt, object group,
  tags), canonicalized to bytes by the caller.
- ``kv_rank``: the KV rank shared by the batch.
- ``chunk_hashes``: one contiguous read-only buffer of ``n * hash_len``
  bytes; key ``i`` is bytes ``[i * hash_len, (i + 1) * hash_len)``.

Two keys are equal when ``prefix_id``, ``kv_rank`` and the chunk hash bytes
are all equal.

Batch results:

- status: ``bytes`` of length ``n``; byte ``i`` is a :class:`Status` value.
- handles: ``bytes`` of length ``n * 8``; entry ``i`` is a native-endian
  ``uint64`` (``memoryview(b).cast("Q")``), and is 0 where the status is not
  ``SUCCESS``.

Concurrency: every method may be called from many threads at once and
releases the GIL while it works. The transition of a single key is atomic.
A batch is not atomic as a whole: another thread may observe some of its
keys updated and others not yet. Keys within one batch are processed in
order, so a duplicated key sees the effect of its earlier occurrence.

Left out on purpose (present in ``BaseL1Manager``): lock TTLs, writer tags
(several writers staging one key), temporary objects, listeners, events and
memory allocation.
"""

# Standard
from typing import Protocol
import enum


class Status(enum.IntEnum):
    """Per-key result of a batch method.

    The names and meanings follow ``lmcache.v1.distributed.error.L1Error``.
    """

    SUCCESS = 0
    KEY_NOT_EXIST = 1
    KEY_NOT_READABLE = 2
    KEY_NOT_WRITABLE = 3
    KEY_IN_WRONG_STATE = 4


class L1IndexProtocol(Protocol):
    """Per-key state table of an L1 cache. See the module docstring."""

    def __init__(self, hash_len: int) -> None:
        """Create an empty index.

        Args:
            hash_len: Length in bytes of every chunk hash. Must be >= 1.

        Raises:
            ValueError: If ``hash_len`` is less than 1.
        """
        ...

    def intern_prefix(self, prefix: bytes) -> int:
        """Return the id of a key prefix, assigning one on first use.

        Args:
            prefix: Canonical bytes of the request-wide key fields.

        Returns:
            A non-negative id. The same bytes always return the same id for
            the lifetime of the index; different bytes return different ids.
        """
        ...

    def reserve_write(
        self,
        prefix_id: int,
        kv_rank: int,
        chunk_hashes: bytes,
        handles: bytes,
    ) -> bytes:
        """Stage one object per key.

        A staged key is invisible to every read method until
        ``finish_write`` admits it.

        Args:
            prefix_id: Id from ``intern_prefix``.
            kv_rank: KV rank of the batch.
            chunk_hashes: ``n * hash_len`` bytes of chunk hashes.
            handles: ``n * 8`` bytes, one ``uint64`` handle per key.

        Returns:
            Status bytes. ``KEY_NOT_WRITABLE`` when the key is already
            resident or already staged; the supplied handle is then not
            stored and stays owned by the caller.

        Raises:
            ValueError: If ``prefix_id`` is unknown, ``chunk_hashes`` is not
                a multiple of ``hash_len``, or ``handles`` does not hold
                exactly one handle per key.
        """
        ...

    def finish_write(self, prefix_id: int, kv_rank: int, chunk_hashes: bytes) -> bytes:
        """Admit staged keys as resident and mark them most recently used.

        Args:
            prefix_id: Id from ``intern_prefix``.
            kv_rank: KV rank of the batch.
            chunk_hashes: ``n * hash_len`` bytes of chunk hashes.

        Returns:
            Status bytes. ``KEY_NOT_EXIST`` when the key is not staged.

        Raises:
            ValueError: As for ``reserve_write``.
        """
        ...

    def reserve_read(
        self,
        prefix_id: int,
        kv_rank: int,
        chunk_hashes: bytes,
        read_locks: int = 1,
    ) -> tuple[bytes, bytes]:
        """Take read locks on resident keys and mark them most recently used.

        Args:
            prefix_id: Id from ``intern_prefix``.
            kv_rank: KV rank of the batch.
            chunk_hashes: ``n * hash_len`` bytes of chunk hashes.
            read_locks: Read locks to add per key. Must be >= 1.

        Returns:
            ``(status, handles)``. ``KEY_NOT_EXIST`` when the key is not
            resident, including when it is only staged.

        Raises:
            ValueError: As for ``reserve_write``, or if ``read_locks`` < 1.
        """
        ...

    def unsafe_read(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes
    ) -> tuple[bytes, bytes]:
        """Look up read-locked keys without changing any lock or the LRU order.

        Args:
            prefix_id: Id from ``intern_prefix``.
            kv_rank: KV rank of the batch.
            chunk_hashes: ``n * hash_len`` bytes of chunk hashes.

        Returns:
            ``(status, handles)``. ``KEY_NOT_EXIST`` when the key is not
            resident; ``KEY_NOT_READABLE`` when it holds no read lock.

        Raises:
            ValueError: As for ``reserve_write``.
        """
        ...

    def finish_read(
        self,
        prefix_id: int,
        kv_rank: int,
        chunk_hashes: bytes,
        read_locks: int = 1,
    ) -> bytes:
        """Release read locks.

        Args:
            prefix_id: Id from ``intern_prefix``.
            kv_rank: KV rank of the batch.
            chunk_hashes: ``n * hash_len`` bytes of chunk hashes.
            read_locks: Read locks to release per key. Must be >= 1. The
                lock count never goes below zero.

        Returns:
            Status bytes. ``KEY_NOT_EXIST`` when the key is not resident;
            ``KEY_IN_WRONG_STATE`` when it holds no read lock.

        Raises:
            ValueError: As for ``reserve_write``, or if ``read_locks`` < 1.
        """
        ...

    def touch(self, prefix_id: int, kv_rank: int, chunk_hashes: bytes) -> None:
        """Mark resident keys most recently used; other keys are ignored.

        Args:
            prefix_id: Id from ``intern_prefix``.
            kv_rank: KV rank of the batch.
            chunk_hashes: ``n * hash_len`` bytes of chunk hashes.

        Raises:
            ValueError: As for ``reserve_write``.
        """
        ...

    def evict(self, max_count: int) -> bytes:
        """Remove the least recently used resident keys that hold no read lock.

        Args:
            max_count: Upper bound on the number of keys to remove.

        Returns:
            Handles of the removed keys (``k * 8`` bytes, ``k <= max_count``),
            least recently used first. Read-locked and staged keys are
            skipped and stay in the index. With a single caller the order is
            exact; between calls that race on other threads it is
            unspecified.

        Raises:
            ValueError: If ``max_count`` is negative.
        """
        ...

    def resident_count(self) -> int:
        """Return the number of resident keys."""
        ...

    def staged_count(self) -> int:
        """Return the number of staged keys."""
        ...
