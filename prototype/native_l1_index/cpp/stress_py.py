# SPDX-License-Identifier: Apache-2.0
"""Many Python threads driving every L1Index method on a small shared key
space, through the real binding (GIL released in each call).

Used for the sanitizer run of the Python module; see DEVLOG.md. Usage:
``python stress_py.py [threads] [iters]``.
"""

# Standard
import random
import struct
import sys
import threading

# First Party
import lmcache_l1_index_cpp

HASH_LEN = 16
SUCCESS = 0


def main(num_threads: int, iters: int) -> None:
    idx = lmcache_l1_index_cpp.L1Index(HASH_LEN)
    prefixes = [idx.intern_prefix(b"a"), idx.intern_prefix(b"b")]
    written = [0] * num_threads
    evicted: list[bytes] = []
    lock = threading.Lock()
    stop = threading.Event()

    def worker(t: int) -> None:
        rng = random.Random(t)
        next_handle = (t + 1) << 40
        for _ in range(iters):
            p = rng.choice(prefixes)
            rank = rng.randrange(2)
            ids = [rng.randrange(256) for _ in range(rng.randrange(1, 17))]
            keys = b"".join(i.to_bytes(HASH_LEN, "little") for i in ids)
            n = len(ids)
            handles = struct.pack(f"={n}Q", *range(next_handle, next_handle + n))
            next_handle += n
            st = idx.reserve_write(p, rank, keys, handles)
            for i, s in enumerate(st):
                if s == SUCCESS:
                    written[t] += 1
                    k = keys[i * HASH_LEN : (i + 1) * HASH_LEN]
                    assert idx.finish_write(p, rank, k) == b"\x00"
            r = rng.randrange(1, 4)
            st, _ = idx.reserve_read(p, rank, keys, r)
            idx.touch(p, rank, keys)
            idx.unsafe_read(p, rank, keys)
            for i, s in enumerate(st):
                if s == SUCCESS:
                    k = keys[i * HASH_LEN : (i + 1) * HASH_LEN]
                    idx.finish_read(p, rank, k, r)
            idx.resident_count()
            idx.staged_count()
            if rng.randrange(8) == 0:
                out = idx.evict(rng.randrange(32))
                with lock:
                    evicted.append(out)

    def evictor() -> None:
        while not stop.is_set():
            out = idx.evict(64)
            with lock:
                evicted.append(out)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
    ev = threading.Thread(target=evictor)
    for th in threads:
        th.start()
    ev.start()
    for th in threads:
        th.join()
    stop.set()
    ev.join()

    assert idx.staged_count() == 0
    resident = idx.resident_count()
    rest = idx.evict(1 << 40)
    assert len(rest) == resident * 8
    evicted.append(rest)
    all_handles = [h for b in evicted for h in memoryview(b).cast("Q")]
    assert len(all_handles) == len(set(all_handles)) == sum(written)
    print(f"stress_py: {num_threads} threads, {len(all_handles)} objects OK")


if __name__ == "__main__":
    main(
        int(sys.argv[1]) if len(sys.argv) > 1 else 8,
        int(sys.argv[2]) if len(sys.argv) > 2 else 2000,
    )
