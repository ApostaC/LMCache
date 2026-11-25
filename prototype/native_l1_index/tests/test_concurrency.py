# SPDX-License-Identifier: Apache-2.0
"""Concurrency tests for ``L1IndexProtocol``.

The contract makes each key's transition atomic but not a batch as a whole.
These tests race many threads on shared keys and check invariants that hold
under that contract no matter how the batches interleave.
"""

# Standard
from collections import Counter
from collections.abc import Callable
import random
import threading

# Third Party
from batch import handle_list, handles, hash_range, hashes, statuses
from interface import Status
import pytest

S = Status
THREADS = 8
KEYS = 512


def _run_threads(n: int, body: Callable[[int], None]) -> None:
    """Run ``body(thread_no)`` on ``n`` threads released together; re-raise
    the first failure."""
    barrier = threading.Barrier(n)
    errors: list[BaseException] = []

    def run(t: int) -> None:
        try:
            barrier.wait()
            body(t)
        except BaseException as exc:  # surfaced in the main thread below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(t,)) for t in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def _shuffled_ids(seed: int) -> list[int]:
    ids = list(range(KEYS))
    random.Random(seed).shuffle(ids)
    return ids


def test_racing_reserve_write_has_one_winner_per_key(index) -> None:
    pid = index.intern_prefix(b"p")
    wins: list[list[int]] = [[] for _ in range(THREADS)]

    def body(t: int) -> None:
        # Each thread uses its own key order, so batches interleave key by key.
        ids = _shuffled_ids(t)
        status = statuses(
            index.reserve_write(
                pid, 0, hashes(*ids), handles(*(t * KEYS + i + 1 for i in ids))
            )
        )
        wins[t] = [i for i, s in zip(ids, status, strict=True) if s == S.SUCCESS]
        assert set(status) <= {S.SUCCESS, S.KEY_NOT_WRITABLE}

    _run_threads(THREADS, body)

    winner = {i: t for t in range(THREADS) for i in wins[t]}
    assert sum(len(w) for w in wins) == KEYS == len(winner)
    assert index.staged_count() == KEYS
    h = hash_range(0, KEYS)
    index.finish_write(pid, 0, h)
    # Each key keeps the handle of the thread that won it.
    assert handle_list(index.reserve_read(pid, 0, h)[1]) == [
        winner[i] * KEYS + i + 1 for i in range(KEYS)
    ]


def test_racing_finish_write_admits_each_key_once(index) -> None:
    pid = index.intern_prefix(b"p")
    h = hash_range(0, KEYS)
    index.reserve_write(pid, 0, h, handles(*range(1, KEYS + 1)))
    successes: Counter[int] = Counter()
    lock = threading.Lock()

    def body(t: int) -> None:
        ids = _shuffled_ids(t)
        status = statuses(index.finish_write(pid, 0, hashes(*ids)))
        assert set(status) <= {S.SUCCESS, S.KEY_NOT_EXIST}
        with lock:
            successes.update(
                i for i, s in zip(ids, status, strict=True) if s == S.SUCCESS
            )

    _run_threads(THREADS, body)

    assert successes == Counter(range(KEYS))
    assert (index.resident_count(), index.staged_count()) == (KEYS, 0)


def test_racing_read_locks_lose_no_update(index) -> None:
    pid = index.intern_prefix(b"p")
    h = hash_range(0, KEYS)
    index.reserve_write(pid, 0, h, handles(*range(1, KEYS + 1)))
    index.finish_write(pid, 0, h)
    rounds = 50

    def body(t: int) -> None:
        for _ in range(rounds):
            assert index.reserve_read(pid, 0, h, read_locks=2)[0] == bytes(KEYS)
            assert index.finish_read(pid, 0, h) == bytes(KEYS)
            assert index.finish_read(pid, 0, h) == bytes(KEYS)

    _run_threads(THREADS, body)

    # Every lock was released exactly once, so no key is still locked.
    assert statuses(index.unsafe_read(pid, 0, h)[0]) == [S.KEY_NOT_READABLE] * KEYS
    assert len(index.evict(KEYS)) == 8 * KEYS


def test_evict_never_takes_a_read_locked_key_under_load(index) -> None:
    pid = index.intern_prefix(b"p")
    pinned = hash_range(0, 64)
    index.reserve_write(pid, 0, pinned, handles(*range(1, 65)))
    index.finish_write(pid, 0, pinned)
    index.reserve_read(pid, 0, pinned)
    evicted: list[int] = []
    lock = threading.Lock()

    def body(t: int) -> None:
        if t % 2 == 0:  # writers churn fresh keys
            for r in range(40):
                start = 1000 + (t * 40 + r) * 32
                h = hash_range(start, start + 32)
                index.reserve_write(pid, 0, h, handles(*range(start, start + 32)))
                index.finish_write(pid, 0, h)
        else:  # evictors
            for _ in range(80):
                out = handle_list(index.evict(16))
                with lock:
                    evicted.extend(out)

    _run_threads(THREADS, body)

    assert not set(evicted) & set(range(1, 65))
    assert len(evicted) == len(set(evicted))
    status, out = index.unsafe_read(pid, 0, pinned)
    assert status == bytes(64) and handle_list(out) == list(range(1, 65))


@pytest.mark.parametrize("seed", [0, 1])
def test_mixed_race_conserves_handles(index, seed: int) -> None:
    """Racing reserve/finish/read/touch/evict on overlapping keys: every
    accepted handle ends up evicted exactly once or still in the index, and
    the counts match what is left."""
    pid = index.intern_prefix(b"p")
    pool = 256
    accepted: list[int] = []
    evicted: list[int] = []
    lock = threading.Lock()

    def body(t: int) -> None:
        rng = random.Random(seed * 1000 + t)
        for step in range(300):
            ids = rng.sample(range(pool), 8)
            h = hashes(*ids)
            op = rng.randrange(5)
            if op == 0:
                hs = [(t << 32) | (step << 8) | j | 1 << 48 for j in range(8)]
                status = statuses(index.reserve_write(pid, 0, h, handles(*hs)))
                with lock:
                    accepted.extend(
                        x for x, s in zip(hs, status, strict=True) if s == S.SUCCESS
                    )
            elif op == 1:
                index.finish_write(pid, 0, h)
            elif op == 2:
                status, _ = index.reserve_read(pid, 0, h)
                got = [i for i, s in zip(ids, status, strict=True) if s == S.SUCCESS]
                if got:
                    index.finish_read(pid, 0, hashes(*got))
            elif op == 3:
                index.touch(pid, 0, h)
            else:
                out = handle_list(index.evict(4))
                with lock:
                    evicted.extend(out)

    _run_threads(THREADS, body)

    # Admit what is still staged; every read lock was released, so the rest
    # can be evicted.
    all_keys = hash_range(0, pool)
    staged = index.staged_count()
    admitted = statuses(index.finish_write(pid, 0, all_keys)).count(S.SUCCESS)
    assert admitted == staged
    resident = index.resident_count()
    remaining = handle_list(index.evict(pool))
    assert len(remaining) == resident
    assert (index.resident_count(), index.staged_count()) == (0, 0)
    assert Counter(evicted + remaining) == Counter(accepted)
