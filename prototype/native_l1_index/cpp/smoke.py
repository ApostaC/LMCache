# SPDX-License-Identifier: Apache-2.0
"""Smoke check of lmcache_l1_index_cpp.L1Index: every method once.

Not the contract suite (another session owns that); run with
``python prototype/native_l1_index/cpp/smoke.py`` after building.
"""

# Standard
from pathlib import Path
import struct
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Third Party
from interface import Status  # noqa: E402

# First Party
import lmcache_l1_index_cpp  # noqa: E402

HASH_LEN = 32
OK = Status.SUCCESS


def keys(*ids: int) -> bytes:
    return b"".join(i.to_bytes(HASH_LEN, "little") for i in ids)


def handles(*hs: int) -> bytes:
    return struct.pack(f"={len(hs)}Q", *hs)


def unpack(b: bytes) -> list[int]:
    return list(memoryview(b).cast("Q"))


def expect_value_error(fn, *args) -> None:
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__}{args} did not raise ValueError")


def main() -> None:
    expect_value_error(lmcache_l1_index_cpp.L1Index, 0)
    idx = lmcache_l1_index_cpp.L1Index(HASH_LEN)

    # intern_prefix: stable, distinct, non-negative.
    p = idx.intern_prefix(b"model-a")
    q = idx.intern_prefix(b"model-b")
    assert p >= 0 and q >= 0 and p != q
    assert idx.intern_prefix(b"model-a") == p

    # ValueError cases.
    expect_value_error(idx.reserve_write, 999, 0, keys(1), handles(1))
    expect_value_error(idx.reserve_write, -1, 0, keys(1), handles(1))
    expect_value_error(idx.reserve_write, p, 0, keys(1)[:-1], handles(1))
    expect_value_error(idx.reserve_write, p, 0, keys(1), handles(1, 2))
    expect_value_error(idx.reserve_read, p, 0, keys(1), 0)
    expect_value_error(idx.finish_read, p, 0, keys(1), 0)
    expect_value_error(idx.evict, -1)

    # reserve_write: duplicate in one batch sees its earlier occurrence.
    st = idx.reserve_write(p, 0, keys(1, 2, 3, 1), handles(11, 12, 13, 99))
    assert list(st) == [OK, OK, OK, Status.KEY_NOT_WRITABLE], list(st)
    assert idx.staged_count() == 3 and idx.resident_count() == 0

    # Staged keys are invisible to reads.
    st, hs = idx.reserve_read(p, 0, keys(1))
    assert list(st) == [Status.KEY_NOT_EXIST] and unpack(hs) == [0]

    # finish_write admits; a second finish or an unknown key is KEY_NOT_EXIST.
    st = idx.finish_write(p, 0, keys(1, 2, 3, 3, 7))
    assert list(st) == [OK, OK, OK, Status.KEY_NOT_EXIST, Status.KEY_NOT_EXIST]
    assert idx.staged_count() == 0 and idx.resident_count() == 3
    # Resident key is not writable; same hash under another prefix/rank is.
    st = idx.reserve_write(p, 0, keys(1), handles(5))
    assert list(st) == [Status.KEY_NOT_WRITABLE]
    st = idx.reserve_write(q, 0, keys(1), handles(21))
    assert list(st) == [OK]
    st = idx.reserve_write(p, 1, keys(1), handles(31))
    assert list(st) == [OK]
    assert idx.staged_count() == 2

    # unsafe_read before any lock: KEY_NOT_READABLE; unknown: KEY_NOT_EXIST.
    st, hs = idx.unsafe_read(p, 0, keys(1, 9))
    assert list(st) == [Status.KEY_NOT_READABLE, Status.KEY_NOT_EXIST]
    assert unpack(hs) == [0, 0]

    # reserve_read takes locks and returns handles (accepts any buffer).
    st, hs = idx.reserve_read(p, 0, memoryview(bytearray(keys(2, 9))), 2)
    assert list(st) == [OK, Status.KEY_NOT_EXIST] and unpack(hs) == [12, 0]
    st, hs = idx.unsafe_read(p, 0, keys(2))
    assert list(st) == [OK] and unpack(hs) == [12]

    # LRU order now (oldest first): 1, 3, 2(locked). Evict skips locked 2.
    idx.touch(p, 0, keys(1, 42))  # 1 becomes MRU; unknown 42 ignored
    assert idx.evict(0) == b""
    out = unpack(idx.evict(10))
    assert out == [13, 11], out
    assert idx.resident_count() == 1

    # finish_read: count floors at zero; then KEY_IN_WRONG_STATE.
    st = idx.finish_read(p, 0, keys(2, 1), 5)
    assert list(st) == [OK, Status.KEY_NOT_EXIST]
    st = idx.finish_read(p, 0, keys(2))
    assert list(st) == [Status.KEY_IN_WRONG_STATE]
    st, _ = idx.unsafe_read(p, 0, keys(2))
    assert list(st) == [Status.KEY_NOT_READABLE]
    assert unpack(idx.evict(10)) == [12]

    # Empty batches.
    assert idx.reserve_write(p, 0, b"", b"") == b""
    assert idx.reserve_read(p, 0, b"") == (b"", b"")

    # Many threads at once: every key written by exactly one thread wins.
    idx2 = lmcache_l1_index_cpp.L1Index(HASH_LEN)
    pid = idx2.intern_prefix(b"x")
    batch = keys(*range(1000))
    wins = []

    def worker(t: int) -> None:
        st = idx2.reserve_write(pid, 0, batch, handles(*([t + 1] * 1000)))
        wins.append(sum(1 for s in st if s == OK))
        idx2.finish_write(pid, 0, batch)
        idx2.reserve_read(pid, 0, batch)
        idx2.finish_read(pid, 0, batch)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert sum(wins) == 1000, wins
    assert idx2.resident_count() == 1000 and idx2.staged_count() == 0
    assert len(idx2.evict(2000)) == 1000 * 8
    print("smoke OK")


if __name__ == "__main__":
    main()
