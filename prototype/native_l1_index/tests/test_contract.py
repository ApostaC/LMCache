# SPDX-License-Identifier: Apache-2.0
"""Single-threaded contract tests for ``L1IndexProtocol``.

Written from the docstrings in ``interface.py`` only. Each test runs against
every importable implementation (see ``conftest.py``).
"""

# Standard
from collections.abc import Callable

# Third Party
from batch import handle_list, handles, hash_range, hashes, statuses
from conftest import HASH_LEN
from interface import L1IndexProtocol, Status
import pytest

S = Status
PREFIX = b"model=test;salt=;group=0"


def _write(
    index: L1IndexProtocol, pid: int, ids: list[int], rank: int = 0
) -> list[Status]:
    """Reserve and finish ``ids`` with handle ``1000 + id``; return the
    finish statuses."""
    h = hashes(*ids)
    assert statuses(
        index.reserve_write(pid, rank, h, handles(*(1000 + i for i in ids)))
    ) == [S.SUCCESS] * len(ids)
    return statuses(index.finish_write(pid, rank, h))


def _evict_all(index: L1IndexProtocol) -> list[int]:
    """Evict every evictable key; return the handles in eviction order."""
    return handle_list(index.evict(1 << 30))


# ---------------------------------------------------------------- arguments


@pytest.mark.parametrize("hash_len", [0, -1])
def test_hash_len_below_one_is_rejected(impl, hash_len: int) -> None:
    with pytest.raises(ValueError):
        impl.create(hash_len, 16)


_BATCH_CALLS: dict[str, Callable[[L1IndexProtocol, int, bytes], object]] = {
    "reserve_write": lambda idx, pid, h: idx.reserve_write(
        pid, 0, h, bytes(8 * (len(h) // HASH_LEN))
    ),
    "finish_write": lambda idx, pid, h: idx.finish_write(pid, 0, h),
    "reserve_read": lambda idx, pid, h: idx.reserve_read(pid, 0, h),
    "unsafe_read": lambda idx, pid, h: idx.unsafe_read(pid, 0, h),
    "finish_read": lambda idx, pid, h: idx.finish_read(pid, 0, h),
    "touch": lambda idx, pid, h: idx.touch(pid, 0, h),
}


@pytest.mark.parametrize("method", list(_BATCH_CALLS))
@pytest.mark.parametrize("defect", ["unknown_prefix", "ragged_hashes"])
def test_batch_methods_reject_malformed_batches(
    index, method: str, defect: str
) -> None:
    pid = index.intern_prefix(PREFIX)
    if defect == "unknown_prefix":
        pid, h = pid + 1000, hashes(1)
    else:
        h = hashes(1) + b"\x00"
    with pytest.raises(ValueError):
        _BATCH_CALLS[method](index, pid, h)


@pytest.mark.parametrize("n_handles", [1, 3])
def test_reserve_write_rejects_handle_count_mismatch(index, n_handles: int) -> None:
    pid = index.intern_prefix(PREFIX)
    with pytest.raises(ValueError):
        index.reserve_write(pid, 0, hashes(1, 2), handles(*range(n_handles)))
    assert index.staged_count() == 0


@pytest.mark.parametrize("method", ["reserve_read", "finish_read"])
@pytest.mark.parametrize("read_locks", [0, -1])
def test_read_locks_below_one_are_rejected(index, method: str, read_locks: int) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    with pytest.raises(ValueError):
        getattr(index, method)(pid, 0, hashes(1), read_locks)


def test_evict_rejects_negative_max_count(index) -> None:
    with pytest.raises(ValueError):
        index.evict(-1)


# ---------------------------------------------------------------- key identity


def test_intern_prefix_is_stable_and_distinct(index) -> None:
    a = index.intern_prefix(b"a")
    b = index.intern_prefix(b"b")
    assert a >= 0 and b >= 0 and a != b
    assert index.intern_prefix(b"a") == a
    assert index.intern_prefix(b"b") == b


@pytest.mark.parametrize("field", ["prefix_id", "kv_rank", "chunk_hash"])
def test_keys_differing_in_one_field_are_distinct(index, field: str) -> None:
    p0, p1 = index.intern_prefix(b"p0"), index.intern_prefix(b"p1")
    first = (p0, 0, hashes(1))
    second = {
        "prefix_id": (p1, 0, hashes(1)),
        "kv_rank": (p0, 1, hashes(1)),
        "chunk_hash": (p0, 0, hashes(2)),
    }[field]
    assert statuses(index.reserve_write(*first, handles(1))) == [S.SUCCESS]
    assert statuses(index.reserve_write(*second, handles(2))) == [S.SUCCESS]
    # The identical key collides.
    assert statuses(index.reserve_write(*first, handles(3))) == [S.KEY_NOT_WRITABLE]
    assert index.staged_count() == 2


# ---------------------------------------------------------------- writes


def test_staged_keys_are_invisible_until_finish_write(index) -> None:
    pid = index.intern_prefix(PREFIX)
    h = hashes(1, 2)
    assert statuses(index.reserve_write(pid, 0, h, handles(11, 12))) == [S.SUCCESS] * 2
    assert (index.staged_count(), index.resident_count()) == (2, 0)

    status, out = index.reserve_read(pid, 0, h)
    assert statuses(status) == [S.KEY_NOT_EXIST] * 2
    assert handle_list(out) == [0, 0]
    assert statuses(index.unsafe_read(pid, 0, h)[0]) == [S.KEY_NOT_EXIST] * 2
    assert statuses(index.finish_read(pid, 0, h)) == [S.KEY_NOT_EXIST] * 2
    assert index.evict(10) == b""

    assert statuses(index.finish_write(pid, 0, h)) == [S.SUCCESS] * 2
    assert (index.staged_count(), index.resident_count()) == (0, 2)
    status, out = index.reserve_read(pid, 0, h)
    assert statuses(status) == [S.SUCCESS] * 2
    assert handle_list(out) == [11, 12]


@pytest.mark.parametrize("state", ["staged", "resident"])
def test_reserve_write_rejects_existing_key_and_keeps_its_handle(
    index, state: str
) -> None:
    pid = index.intern_prefix(PREFIX)
    index.reserve_write(pid, 0, hashes(1), handles(11))
    if state == "resident":
        index.finish_write(pid, 0, hashes(1))

    assert statuses(index.reserve_write(pid, 0, hashes(1), handles(99))) == [
        S.KEY_NOT_WRITABLE
    ]
    if state == "staged":
        index.finish_write(pid, 0, hashes(1))
    assert handle_list(index.reserve_read(pid, 0, hashes(1))[1]) == [11]
    assert index.resident_count() == 1


@pytest.mark.parametrize("state", ["never_written", "already_resident"])
def test_finish_write_requires_a_staged_key(index, state: str) -> None:
    pid = index.intern_prefix(PREFIX)
    if state == "already_resident":
        _write(index, pid, [1])
    assert statuses(index.finish_write(pid, 0, hashes(1))) == [S.KEY_NOT_EXIST]
    assert index.staged_count() == 0


# ---------------------------------------------------------------- reads


def test_reserve_read_reports_each_key_and_zeroes_failed_handles(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1, 3])
    index.reserve_write(pid, 0, hashes(2), handles(1002))  # staged only

    status, out = index.reserve_read(pid, 0, hashes(1, 2, 3, 4))
    assert statuses(status) == [S.SUCCESS, S.KEY_NOT_EXIST, S.SUCCESS, S.KEY_NOT_EXIST]
    assert handle_list(out) == [1001, 0, 1003, 0]


def test_unsafe_read_needs_a_read_lock(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1, 2])
    index.reserve_read(pid, 0, hashes(2))

    status, out = index.unsafe_read(pid, 0, hashes(1, 2, 3))
    assert statuses(status) == [S.KEY_NOT_READABLE, S.SUCCESS, S.KEY_NOT_EXIST]
    assert handle_list(out) == [0, 1002, 0]
    # unsafe_read itself takes no lock.
    index.finish_read(pid, 0, hashes(2))
    assert statuses(index.unsafe_read(pid, 0, hashes(2))[0]) == [S.KEY_NOT_READABLE]


def test_read_locks_are_counted(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    h = hashes(1)
    index.reserve_read(pid, 0, h, read_locks=3)
    index.reserve_read(pid, 0, h)  # 4 locks

    assert statuses(index.finish_read(pid, 0, h, read_locks=2)) == [S.SUCCESS]
    assert statuses(index.finish_read(pid, 0, h)) == [S.SUCCESS]
    assert statuses(index.unsafe_read(pid, 0, h)[0]) == [S.SUCCESS]  # 1 left
    assert statuses(index.finish_read(pid, 0, h)) == [S.SUCCESS]
    assert statuses(index.unsafe_read(pid, 0, h)[0]) == [S.KEY_NOT_READABLE]
    assert statuses(index.finish_read(pid, 0, h)) == [S.KEY_IN_WRONG_STATE]


def test_finish_read_floors_lock_count_at_zero(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    h = hashes(1)
    index.reserve_read(pid, 0, h)
    assert statuses(index.finish_read(pid, 0, h, read_locks=5)) == [S.SUCCESS]
    assert statuses(index.unsafe_read(pid, 0, h)[0]) == [S.KEY_NOT_READABLE]
    # Had the count gone negative, one new lock would not make it readable.
    index.reserve_read(pid, 0, h)
    assert statuses(index.unsafe_read(pid, 0, h)[0]) == [S.SUCCESS]


# ---------------------------------------------------------------- LRU and evict


def test_evict_returns_least_recently_written_first(index) -> None:
    pid = index.intern_prefix(PREFIX)
    for i in (1, 2, 3, 4):
        _write(index, pid, [i])
    assert handle_list(index.evict(2)) == [1001, 1002]
    assert index.resident_count() == 2
    assert _evict_all(index) == [1003, 1004]
    assert index.resident_count() == 0
    assert index.evict(1) == b""


@pytest.mark.baseline_gap("LRUEvictionPolicy inserts a batch in reverse (gap 7)")
def test_evict_order_within_a_batch_follows_key_order(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1, 2, 3])
    assert _evict_all(index) == [1001, 1002, 1003]


def test_evict_zero_removes_nothing(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    assert index.evict(0) == b""
    assert index.resident_count() == 1


_RECENCY_OPS: dict[
    str, tuple[Callable[[L1IndexProtocol, int, bytes], object], bool]
] = {
    # op -> (call, whether it makes the key most recently used)
    "touch": (lambda idx, pid, h: idx.touch(pid, 0, h), True),
    "reserve_read": (lambda idx, pid, h: idx.reserve_read(pid, 0, h), True),
    "unsafe_read": (lambda idx, pid, h: idx.unsafe_read(pid, 0, h), False),
}


@pytest.mark.parametrize("op", list(_RECENCY_OPS))
def test_recency_is_refreshed_by_touch_and_reserve_read_only(index, op: str) -> None:
    pid = index.intern_prefix(PREFIX)
    for i in (1, 2, 3):
        _write(index, pid, [i])
    # unsafe_read needs a read lock to find the key at all.
    index.reserve_read(pid, 0, hashes(1))
    index.touch(pid, 0, hashes(2))
    index.touch(pid, 0, hashes(3))  # order now 1, 2, 3

    call, refreshes = _RECENCY_OPS[op]
    call(index, pid, hashes(1))
    index.finish_read(pid, 0, hashes(1), read_locks=2 if op == "reserve_read" else 1)

    expected = [1002, 1003, 1001] if refreshes else [1001, 1002, 1003]
    assert _evict_all(index) == expected


def test_touch_ignores_keys_that_are_not_resident(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    index.reserve_write(pid, 0, hashes(2), handles(1002))
    index.touch(pid, 0, hashes(2, 3))
    assert (index.resident_count(), index.staged_count()) == (1, 1)
    assert (
        statuses(index.reserve_read(pid, 0, hashes(2, 3))[0]) == [S.KEY_NOT_EXIST] * 2
    )


def test_evict_skips_read_locked_and_staged_keys(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1, 2, 3])
    index.reserve_read(pid, 0, hashes(2))
    index.reserve_write(pid, 0, hashes(4), handles(1004))

    assert sorted(_evict_all(index)) == [1001, 1003]
    assert (index.resident_count(), index.staged_count()) == (1, 1)
    assert handle_list(index.unsafe_read(pid, 0, hashes(2))[1]) == [1002]
    assert statuses(index.finish_write(pid, 0, hashes(4))) == [S.SUCCESS]

    index.finish_read(pid, 0, hashes(2))
    assert sorted(_evict_all(index)) == [1002, 1004]


def test_evicted_key_is_gone_and_writable_again(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    _evict_all(index)
    assert statuses(index.reserve_read(pid, 0, hashes(1))[0]) == [S.KEY_NOT_EXIST]
    assert statuses(index.finish_read(pid, 0, hashes(1))) == [S.KEY_NOT_EXIST]
    assert statuses(index.reserve_write(pid, 0, hashes(1), handles(7))) == [S.SUCCESS]


# ---------------------------------------------------------------- duplicates


@pytest.mark.baseline_gap("results are keyed by ObjectKey; repeats collapse (gap 6)")
def test_duplicate_key_in_reserve_write_sees_first_occurrence(index) -> None:
    pid = index.intern_prefix(PREFIX)
    assert statuses(index.reserve_write(pid, 0, hashes(1, 1), handles(11, 12))) == [
        S.SUCCESS,
        S.KEY_NOT_WRITABLE,
    ]
    assert index.staged_count() == 1
    index.finish_write(pid, 0, hashes(1))
    assert handle_list(index.reserve_read(pid, 0, hashes(1))[1]) == [11]


@pytest.mark.baseline_gap("results are keyed by ObjectKey; repeats collapse (gap 6)")
def test_duplicate_key_in_finish_write_sees_first_occurrence(index) -> None:
    pid = index.intern_prefix(PREFIX)
    index.reserve_write(pid, 0, hashes(1), handles(11))
    assert statuses(index.finish_write(pid, 0, hashes(1, 1))) == [
        S.SUCCESS,
        S.KEY_NOT_EXIST,
    ]


def test_duplicate_key_in_reserve_read_takes_a_lock_per_occurrence(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    status, out = index.reserve_read(pid, 0, hashes(1, 1))
    assert statuses(status) == [S.SUCCESS] * 2
    assert handle_list(out) == [1001, 1001]
    index.finish_read(pid, 0, hashes(1))
    assert statuses(index.unsafe_read(pid, 0, hashes(1))[0]) == [S.SUCCESS]


@pytest.mark.baseline_gap("results are keyed by ObjectKey; repeats collapse (gap 6)")
def test_duplicate_key_in_finish_read_sees_first_occurrence(index) -> None:
    pid = index.intern_prefix(PREFIX)
    _write(index, pid, [1])
    index.reserve_read(pid, 0, hashes(1))
    assert statuses(index.finish_read(pid, 0, hashes(1, 1))) == [
        S.SUCCESS,
        S.KEY_IN_WRONG_STATE,
    ]


# ---------------------------------------------------------------- batches


def test_large_batch_round_trip(index) -> None:
    """Every method handles a multi-thousand-key batch key by key."""
    pid = index.intern_prefix(PREFIX)
    n = 5000
    h = hash_range(0, n)
    assert index.reserve_write(pid, 3, h, handles(*range(1, n + 1))) == bytes(n)
    assert index.finish_write(pid, 3, h) == bytes(n)
    status, out = index.reserve_read(pid, 3, h)
    assert status == bytes(n) and handle_list(out) == list(range(1, n + 1))
    assert index.unsafe_read(pid, 3, h)[0] == bytes(n)
    assert index.finish_read(pid, 3, h) == bytes(n)
    assert len(index.evict(n)) == 8 * n
    assert index.resident_count() == 0
