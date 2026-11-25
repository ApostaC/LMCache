# SPDX-License-Identifier: Apache-2.0
"""Python baseline for the native L1 index prototype.

``BaselineL1Index`` implements :class:`interface.L1IndexProtocol` on top of
today's production path, so the benchmark measures what LMCache costs now:

- a real ``DramL1Manager`` (``lmcache/v1/distributed/l1_manager/dram.py``)
  holds the per-key state, with a real ``MixedMemoryAllocator`` pool;
- every key is a real ``ObjectKey`` built from the batch encoding;
- recency is kept by the production ``LRUEvictionPolicy``, attached through
  the production ``L1EvictionPolicy`` listener, and ``evict`` follows the
  production eviction controller (``get_eviction_actions`` filtered by
  ``is_key_evictable``, then ``delete``).

The pool holds one 64-byte object per key (``align_bytes=64``), so 1,000,000
objects need about 64 MB of host memory and no GPU.

Gaps between the real manager and the interface. The adapter bridges the
first four thinly and leaves the rest visible (the contract tests mark the
tests they break with ``baseline_gap``):

1. Caller-supplied handles. The manager hands out ``MemoryObj`` buffers, not
   caller handles, so the adapter keeps ``id(memory_obj) -> handle``. The
   lookup is an int-keyed dict access per key on every read.
2. Allocation. ``reserve_write`` allocates a buffer per key from the pool,
   which the native index does not do. This is part of what LMCache costs now
   and is kept in the measurement.
3. ``evict``. The manager has no eviction; the production eviction
   controller drives it from outside. The adapter converts ``max_count`` into
   the ratio ``get_eviction_actions`` takes and reads each victim's buffer
   with ``get_object_state`` (one more locked lookup per victim) to return
   its handle.
4. Recency on ``reserve_read``. The manager does not touch keys on read; in
   production the storage manager calls ``touch_keys`` separately. The
   adapter calls ``touch_keys`` for the keys it locked.
5. Batch atomicity and locking. Every manager call holds one global lock,
   and the adapter adds one more lock so the handle table stays consistent
   with the manager. The baseline is therefore fully serialized, which is
   today's behavior; it never shows the partial batches the contract allows.
6. Duplicate keys in one batch (not bridged). The manager reports results
   in a dict keyed by ``ObjectKey``, so a repeated key collapses to one
   result. ``reserve_write`` stages the key twice and leaks the first
   buffer; later occurrences do not see the effect of earlier ones.
7. LRU order inside a batch (not bridged). ``LRUEvictionPolicy`` inserts a
   batch in reverse, so the last key of a batch is evicted first (on
   purpose: a later chunk is useless without its prefix). The interface
   processes keys in order, which makes the first key least recently used.
8. TTLs (not bridged). Read and write locks expire; the adapter sets both
   TTLs to ten years so they never do during a run.
9. ``read_locks`` above ``MAX_READ_LOCK_COUNT`` (128) are clamped by the
   manager (not bridged). The adapter rejects ``read_locks < 1`` itself,
   since the manager would clamp it to 1.
10. ``resident_count`` / ``staged_count`` read ``report_status``, which walks
    every object. They are not on any measured path.
"""

# Standard
import sys
import threading

# Third Party
from interface import Status
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction import L1EvictionPolicy
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager

_OBJECT_BYTES = 64
_TEN_YEARS_SECONDS = 10 * 365 * 24 * 3600
_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([16])], dtypes=[torch.float32])
_ZERO_HANDLE = bytes(8)
# L1Error values are enum.auto(); the interface numbers statuses from 0.
# KEY_IS_LOCKED and OUT_OF_MEMORY have no status, so meeting one raises.
_STATUS = {e: int(Status[e.name]) for e in L1Error if e.name in Status.__members__}


def _check_read_locks(read_locks: int) -> None:
    """Reject ``read_locks < 1``, which the manager would clamp to 1."""
    if read_locks < 1:
        raise ValueError(f"read_locks must be >= 1, got {read_locks}")


def _handle_bytes(handle: int) -> bytes:
    """Encode one handle as a native-endian ``uint64``."""
    return handle.to_bytes(8, sys.byteorder)


def _status_bytes(keys: list[ObjectKey], errors: dict[ObjectKey, L1Error]) -> bytes:
    """Encode per-key ``L1Error`` results in batch order."""
    return bytes(_STATUS[errors[key]] for key in keys)


class BaselineL1Index:
    """``L1IndexProtocol`` over today's ``DramL1Manager`` and LRU policy."""

    def __init__(self, hash_len: int, capacity: int = 1 << 16) -> None:
        """Create an empty index backed by a fresh ``DramL1Manager``.

        Args:
            hash_len: Length in bytes of every chunk hash. Must be >= 1.
            capacity: Number of objects (resident plus staged) the memory
                pool can hold at once; each takes 64 bytes. Not part of the
                interface: the native index owns no memory.

        Raises:
            ValueError: If ``hash_len`` is less than 1.
        """
        if hash_len < 1:
            raise ValueError(f"hash_len must be >= 1, got {hash_len}")
        self._hash_len = hash_len
        self._lock = threading.Lock()
        self._prefix_ids: dict[bytes, int] = {}
        self._model_names: list[str] = []
        self._handles: dict[int, int] = {}

        config = L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=capacity * _OBJECT_BYTES,
                use_lazy=False,
                align_bytes=_OBJECT_BYTES,
                shm_name="",
            ),
            write_ttl_seconds=_TEN_YEARS_SECONDS,
            read_ttl_seconds=_TEN_YEARS_SECONDS,
        )
        self._manager = DramL1Manager(config)
        self._policy = LRUEvictionPolicy()
        self._manager.register_listener(L1EvictionPolicy(self._policy))

    def intern_prefix(self, prefix: bytes) -> int:
        """See ``L1IndexProtocol.intern_prefix``."""
        with self._lock:
            prefix_id = self._prefix_ids.get(prefix)
            if prefix_id is None:
                prefix_id = len(self._model_names)
                self._prefix_ids[prefix] = prefix_id
                # The hex form satisfies ObjectKey's model_name rules for any
                # bytes; one str object per prefix keeps its hash cached.
                self._model_names.append(prefix.hex())
            return prefix_id

    def reserve_write(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes, handles: bytes
    ) -> bytes:
        """See ``L1IndexProtocol.reserve_write``."""
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        if len(handles) != len(keys) * 8:
            raise ValueError(
                f"handles holds {len(handles)} bytes, expected {len(keys) * 8}"
            )
        handle_view = memoryview(handles).cast("Q")
        with self._lock:
            results = self._manager.reserve_write(keys, [False] * len(keys), _LAYOUT)
            status = bytearray(len(keys))
            for i, key in enumerate(keys):
                error, memory_obj = results[key]
                status[i] = _STATUS[error]
                if error == L1Error.SUCCESS and memory_obj is not None:
                    self._handles[id(memory_obj)] = handle_view[i]
        return bytes(status)

    def finish_write(self, prefix_id: int, kv_rank: int, chunk_hashes: bytes) -> bytes:
        """See ``L1IndexProtocol.finish_write``."""
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        with self._lock:
            return _status_bytes(keys, self._manager.finish_write(keys))

    def reserve_read(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes, read_locks: int = 1
    ) -> tuple[bytes, bytes]:
        """See ``L1IndexProtocol.reserve_read``."""
        _check_read_locks(read_locks)
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        with self._lock:
            results = self._manager.reserve_read(keys, read_locks)
            status, handles = self._read_results(keys, results)
            locked = [key for i, key in enumerate(keys) if status[i] == 0]
            self._manager.touch_keys(locked)
        return status, handles

    def unsafe_read(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes
    ) -> tuple[bytes, bytes]:
        """See ``L1IndexProtocol.unsafe_read``."""
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        with self._lock:
            return self._read_results(keys, self._manager.unsafe_read(keys))

    def finish_read(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes, read_locks: int = 1
    ) -> bytes:
        """See ``L1IndexProtocol.finish_read``."""
        _check_read_locks(read_locks)
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        with self._lock:
            return _status_bytes(keys, self._manager.finish_read(keys, read_locks))

    def touch(self, prefix_id: int, kv_rank: int, chunk_hashes: bytes) -> None:
        """See ``L1IndexProtocol.touch``."""
        keys = self._keys(prefix_id, kv_rank, chunk_hashes)
        with self._lock:
            self._manager.touch_keys(keys)

    def evict(self, max_count: int) -> bytes:
        """See ``L1IndexProtocol.evict``."""
        if max_count < 0:
            raise ValueError(f"max_count must be >= 0, got {max_count}")
        with self._lock:
            tracked = self._policy.get_num_tracked_keys()
            if max_count == 0 or tracked == 0:
                return b""
            # get_eviction_actions takes a fraction of the tracked keys and
            # truncates; the half-key margin keeps float error from losing one.
            ratio = min(1.0, (max_count + 0.5) / tracked)
            actions = self._policy.get_eviction_actions(
                ratio, key_eligible_filter=self._manager.is_key_evictable
            )
            victims: list[ObjectKey] = []
            handles: list[int] = []
            for action in actions:
                for key in action.keys:
                    state = self._manager.get_object_state(key)
                    if state is None:
                        continue
                    victims.append(key)
                    handles.append(self._handles.pop(id(state.memory_obj)))
            deleted = self._manager.delete(victims)
            out = bytearray()
            for key, handle in zip(victims, handles, strict=True):
                if deleted[key] == L1Error.SUCCESS:
                    out += _handle_bytes(handle)
            return bytes(out)

    def resident_count(self) -> int:
        """See ``L1IndexProtocol.resident_count``."""
        status = self._manager.report_status()
        return status["total_object_count"] - status["staging_object_count"]

    def staged_count(self) -> int:
        """See ``L1IndexProtocol.staged_count``."""
        return self._manager.report_status()["staging_object_count"]

    def close(self) -> None:
        """Free the memory pool. Not part of the interface."""
        self._manager.close()

    def _keys(
        self, prefix_id: int, kv_rank: int, chunk_hashes: bytes
    ) -> list[ObjectKey]:
        """Decode the batch encoding into ``ObjectKey`` objects.

        Raises:
            ValueError: If ``prefix_id`` is unknown or ``chunk_hashes`` is not
                a multiple of ``hash_len``.
        """
        if not 0 <= prefix_id < len(self._model_names):
            raise ValueError(f"unknown prefix_id {prefix_id}")
        if len(chunk_hashes) % self._hash_len != 0:
            raise ValueError(
                f"chunk_hashes holds {len(chunk_hashes)} bytes, "
                f"not a multiple of hash_len={self._hash_len}"
            )
        model_name = self._model_names[prefix_id]
        step = self._hash_len
        raw = bytes(chunk_hashes)
        return [
            ObjectKey(
                chunk_hash=raw[i : i + step], model_name=model_name, kv_rank=kv_rank
            )
            for i in range(0, len(raw), step)
        ]

    def _read_results(
        self, keys: list[ObjectKey], results: dict
    ) -> tuple[bytes, bytes]:
        """Encode ``(L1Error, MemoryObj)`` results as status and handle bytes."""
        status = bytearray(len(keys))
        handles = bytearray()
        for i, key in enumerate(keys):
            error, memory_obj = results[key]
            status[i] = _STATUS[error]
            if error == L1Error.SUCCESS and memory_obj is not None:
                handles += _handle_bytes(self._handles[id(memory_obj)])
            else:
                handles += _ZERO_HANDLE
        return bytes(status), bytes(handles)
