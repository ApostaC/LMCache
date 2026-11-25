# SPDX-License-Identifier: Apache-2.0
"""Smoke check of ``lmcache_l1_index_rs.L1Index``: every method once.

Not the contract suite (the testbed session owns that). Run after installing
the wheel built from ``rust/l1_index``:

    python prototype/native_l1_index/rust/smoke.py
"""

# Standard
from pathlib import Path
import sys
import threading

# Third Party
import lmcache_l1_index_rs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Third Party
from interface import Status  # noqa: E402

HASH_LEN = 16
OK = Status.SUCCESS


def keys(*ks: int) -> bytes:
    return b"".join(k.to_bytes(HASH_LEN, "little") for k in ks)


def handles(*hs: int) -> bytes:
    return b"".join(h.to_bytes(8, sys.byteorder) for h in hs)


def decode(b: bytes) -> list[int]:
    return list(memoryview(b).cast("Q"))


def expect_value_error(fn, *args) -> None:
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__}{args!r} did not raise ValueError")


def main() -> None:
    expect_value_error(lmcache_l1_index_rs.L1Index, 0)
    ix = lmcache_l1_index_rs.L1Index(HASH_LEN)

    p = ix.intern_prefix(b"model-a|salt")
    q = ix.intern_prefix(b"model-b")
    assert p != q and ix.intern_prefix(b"model-a|salt") == p and p >= 0

    # reserve_write: staged keys are invisible; duplicates and re-stage fail.
    st = ix.reserve_write(p, 0, keys(1, 2, 3, 1), handles(11, 12, 13, 99))
    assert list(st) == [OK, OK, OK, Status.KEY_NOT_WRITABLE], list(st)
    assert ix.staged_count() == 3 and ix.resident_count() == 0
    st, hs = ix.reserve_read(p, 0, keys(1))
    assert list(st) == [Status.KEY_NOT_EXIST] and decode(hs) == [0]

    # finish_write: 1, 2, 3 resident in that LRU order; 4 was never staged.
    st = ix.finish_write(p, 0, keys(1, 2, 3, 4))
    assert list(st) == [OK, OK, OK, Status.KEY_NOT_EXIST]
    assert ix.staged_count() == 0 and ix.resident_count() == 3
    assert list(ix.reserve_write(p, 0, keys(1), handles(5))) == [
        Status.KEY_NOT_WRITABLE
    ]
    # Same chunk hash under another prefix or rank is a different key.
    assert list(ix.reserve_write(q, 0, keys(1), handles(21))) == [OK]
    assert list(ix.reserve_write(p, 1, keys(1), handles(31))) == [OK]

    # unsafe_read needs a read lock; reserve_read takes one and returns handles.
    st, hs = ix.unsafe_read(p, 0, keys(1, 9))
    assert list(st) == [Status.KEY_NOT_READABLE, Status.KEY_NOT_EXIST]
    st, hs = ix.reserve_read(p, 0, keys(1, 9), read_locks=2)
    assert list(st) == [OK, Status.KEY_NOT_EXIST] and decode(hs) == [11, 0]
    st, hs = ix.unsafe_read(p, 0, keys(1))
    assert list(st) == [OK] and decode(hs) == [11]

    # evict skips the read-locked key 1; LRU now 2, 3, (1 locked).
    assert decode(ix.evict(1)) == [12]
    assert decode(ix.evict(10)) == [13]
    assert ix.resident_count() == 1

    # finish_read: 2 locks held; release 1, then 5 (clamps at 0), then wrong state.
    assert list(ix.finish_read(p, 0, keys(1))) == [OK]
    assert list(ix.finish_read(p, 0, keys(1), 5)) == [OK]
    assert list(ix.finish_read(p, 0, keys(1, 2))) == [
        Status.KEY_IN_WRONG_STATE,
        Status.KEY_NOT_EXIST,
    ]

    # touch reorders LRU: admit 5, 6; touch 1 -> order 5, 6, 1.
    ix.reserve_write(p, 0, keys(5, 6), handles(15, 16))
    ix.finish_write(p, 0, keys(5, 6))
    ix.touch(p, 0, keys(1, 77))
    assert decode(ix.evict(3)) == [15, 16, 11]
    assert decode(ix.evict(0)) == []

    # ValueError cases.
    expect_value_error(ix.reserve_write, 99, 0, keys(1), handles(1))
    expect_value_error(ix.reserve_write, -1, 0, keys(1), handles(1))
    expect_value_error(ix.finish_write, p, 0, b"\x00" * (HASH_LEN + 1))
    expect_value_error(ix.reserve_write, p, 0, keys(1, 2), handles(1))
    expect_value_error(ix.reserve_read, p, 0, keys(1), 0)
    expect_value_error(ix.finish_read, p, 0, keys(1), 0)
    expect_value_error(ix.touch, 99, 0, keys(1))
    expect_value_error(ix.unsafe_read, 99, 0, keys(1))
    expect_value_error(ix.evict, -1)
    assert list(ix.finish_write(p, 0, b"")) == []

    # Threads: disjoint writers, then everything is resident and evictable.
    n_threads, per_thread = 8, 2000

    def writer(t: int) -> None:
        base = t * per_thread
        ks = keys(*range(base, base + per_thread))
        hs = handles(*range(base + 1, base + per_thread + 1))
        assert set(ix.reserve_write(p, 7, ks, hs)) == {OK}
        assert set(ix.finish_write(p, 7, ks)) == {OK}

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    total = n_threads * per_thread
    # q and (p, rank 1) still hold one staged key each.
    assert ix.resident_count() == total and ix.staged_count() == 2
    assert sorted(decode(ix.evict(total + 5))) == list(range(1, total + 1))
    print("smoke OK")


if __name__ == "__main__":
    main()
