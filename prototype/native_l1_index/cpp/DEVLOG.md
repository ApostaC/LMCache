# C++ L1 index prototype: development log

Module `lmcache_l1_index_cpp.L1Index` (pybind11), contract
`prototype/native_l1_index/interface.py`. Written during development on
2026-11-24, on a MacBook (Apple Silicon, 10 performance + 4 efficiency
cores, macOS 15.3, Apple clang 17, libc++), Python 3.12.11, torch 2.15.0.
The build is CPU-only (`NO_GPU_EXT=1`).

## Files

| File | Role |
|---|---|
| `csrc/l1_index/l1_index.h`, `l1_index.cpp` | Core index, with no Python dependency |
| `csrc/l1_index/pybind.cpp` | Binding: buffer handling, `ValueError`s, GIL release |
| `setup_extensions/common_cpp.py` | Registers the extension (the only build-system file changed) |
| `prototype/native_l1_index/cpp/smoke.py` | Calls every method once, plus an 8-thread race |
| `prototype/native_l1_index/cpp/stress.cpp` | C++ stress harness for TSan and ASan |
| `prototype/native_l1_index/cpp/stress_py.py` | Python-thread stress through the binding, for the sanitizer builds |

Build and run:

```bash
NO_GPU_EXT=1 python setup.py build_ext --inplace     # puts lmcache_l1_index_cpp*.so in the repo root
PYTHONPATH=. python prototype/native_l1_index/cpp/smoke.py
```

## Design

**Key and hash.** A key is (prefix_id, kv_rank, chunk-hash bytes). Each key
is hashed once per call, with a 64-bit wyhash-style multiply-mix over the
three fields (`HashKey`). The hash is cached inside the stored `Key`, so
lookups, rehashes and equality checks never hash the bytes again. Equality
compares the cached hash first. Lookups use C++20 heterogeneous lookup
(`is_transparent`) with a borrowed `KeyView`, so a lookup never copies the
chunk hash. Only an insert allocates the `std::string`.

**Sharding.** There are 64 shards (`kShardBits = 6`), chosen by the top 6
bits of the key hash. Each shard is cache-line aligned and holds a
`std::mutex`, an `unordered_map<Key, Entry>`, an intrusive doubly-linked LRU
list of its resident entries, and atomic resident and staged counters.
`resident_count` and `staged_count` sum those counters without taking a lock.

**Batch processing.** A batch call hashes all n keys, counting-sorts the key
indices by shard (stable), and takes each touched shard's mutex once. It then
handles that shard's keys in their original batch order. Equal keys always
land in the same shard, so a duplicated key still sees the effect of its
earlier occurrence. Per-key locking was the first version; it was replaced
because it did not scale (bug 3 below).

**LRU under sharding.** A global logical clock (`std::atomic<uint64_t>`)
orders recency. A call that changes recency (`finish_write`, `reserve_read`,
`touch`) takes one range of n timestamps with a single `fetch_add(n)`, which
keeps the clock from becoming a per-key contention point. Key i of the call
gets timestamp `ts0 + i`. Each shard's list stays sorted by timestamp. When a
racing call that took a later range reached the shard first, the insert walks
back past those few entries (`LruInsertSorted`). `MarkUsed` ignores an older
timestamp.

`evict` locks all 64 shards in index order. Per-key paths hold at most one
shard lock, so this cannot deadlock. It then k-way merges the shard lists
with a min-heap of (timestamp, shard), starting from each shard's oldest
unlocked entry. When calls do not race, this gives the exact global LRU
order across shards; the phase 1 check in `stress.cpp` verifies it against a
reference list over 4,689 evictions. Read-locked entries are skipped and stay
in place. An eviction costs 64 lock acquisitions + O(k log 64) + the number
of locked entries it walks past.

**Lock sites (hand-managed):** 3

1. `ForEachKey`: one `lock_guard` per touched shard. Every batch method goes
   through it.
2. `Evict`: a `unique_lock` array over all shards.
3. `InternPrefix`: `prefix_mu_`.

Code outside the locks also has to get three atomic-ordering decisions right:
the relaxed clock, the relaxed per-shard counters, and the release/acquire
`num_prefixes_` that `IsKnownPrefix` reads without the lock.

## Bugs and what caught them

1. **The module would not import without torch.** `ImportError: Library not
   loaded: @rpath/libc10.dylib`. Registering the extension the same way as
   `lmcache_native` (`torch.utils.cpp_extension.CppExtension`) links libc10,
   libtorch, libtorch_cpu and libtorch_python even though the code uses none
   of them. `lmcache.*` modules hide this because `lmcache` imports torch
   first; a top-level `lmcache_l1_index_cpp` does not. *Caught by:* the first
   import, before the smoke script. *Fix:* new `link_torch=False` spec field,
   which builds a plain `setuptools.Extension` that still uses torch's
   bundled pybind11 headers. `otool -L` now shows only libc++ and libSystem.
2. **Stress-harness bug (test code, not the module).** The first
   `stress.cpp` released read locks with `finish_read(…, 1000)`. That frees
   other threads' locks too, so its own assertion "a key I hold a lock on is
   readable" could fail spuriously. *Caught by:* reading the code before the
   first run. *Fix:* release exactly the count taken.
3. **Poor thread scaling (performance bug).** Each key took and released its
   shard mutex. 8 Python threads calling `reserve_read` + `finish_read` on
   256-key batches over 1M resident keys reached only 1.4× the single-thread
   rate. Even `unsafe_read`, which writes no shared state besides the mutex,
   reached only 2.4×. The cause: the 64 mutex cache lines bounce between
   cores on every key, and macOS `pthread_mutex` falls back to the kernel
   under contention (the stress run showed 8 s of sys time against 3 s of
   user time). *Caught by:* a quick scaling check (`scale.py`, not
   committed). *Fix:* group keys by shard and lock each shard once per call
   (numbers below). The compiler, the sanitizers and the smoke test cannot
   see this kind of bug.
4. **Sanitizer check (deliberate).** To confirm the tooling works, I removed
   the shard lock from `UnsafeRead` in a scratch copy. The compiler accepted
   it silently; C++ has no check that `map` is only touched under `mu`
   (Clang `-Wthread-safety` annotations would need an annotated mutex
   wrapper). TSan reported the data race (in `__hash_table::__do_rehash`),
   both in the C++ harness and through Python. For the Rust comparison:
   in C++ this class of bug is found at runtime by TSan, not at compile time.

The code had no compile errors and no warnings under `-Wall -Wextra`. Only
clang-format layout fixes were needed. The clang-format that pip installed
was 23.1.5, but pre-commit pins 20.1.3, so I re-ran formatting with
`uvx --from clang-format==20.1.3`. isort classifies
`import lmcache_l1_index_cpp` as First Party only while the built `.so` sits
in the repo root. The smoke script passed on its first
run after bug 1 was fixed.

The testbed session's contract suite (branch `claude/l1-index-testbed-19ad4a`,
commit 620f722d8, run from a scratch export: `pytest prototype/native_l1_index/tests -k cpp`)
gave **54 passed, 0 failed** against the final module.

## Sanitizers

All runs below are on the final code (after the shard-grouping change).
Reports: 0 TSan warnings, 0 ASan errors, 0 UBSan runtime errors.

| Run | Build | Workload | Result |
|---|---|---|---|
| C++ harness, TSan | `-fsanitize=thread -O1` | phase 1 + 16 threads × 5,000 iters + 1 evictor thread (650K objects) | clean, 30 s |
| C++ harness, ASan+UBSan | `-fsanitize=address,undefined -O1` | phase 1 + 16 threads × 20,000 iters (2.46M objects) | clean, 7 s |
| Python module, TSan | module built with `-fsanitize=thread`, `DYLD_INSERT_LIBRARIES=libclang_rt.tsan_osx_dynamic.dylib` | `stress_py.py 16 2000` (16 Python threads + evictor, every method) | clean |
| Python module, ASan+UBSan | module with `-fsanitize=address,undefined`, ASan and UBSan runtimes preloaded | `stress_py.py 16 2000` and `smoke.py` | clean |

The stress runs check conservation at the end: every successfully staged
handle is evicted exactly once, nothing stays staged, and no read lock is
left behind.

Commands (`$RT` = `$(clang++ -print-resource-dir)/lib/darwin`):

```bash
c++ -std=c++20 -O1 -g -fsanitize=thread -Icsrc/l1_index \
    csrc/l1_index/l1_index.cpp prototype/native_l1_index/cpp/stress.cpp -o stress_tsan
TSAN_OPTIONS=halt_on_error=1 ./stress_tsan 16 5000

# Python: build the module by hand with the sanitizer, preload the runtime.
# Use the real interpreter path, not the venv symlink.
DYLD_INSERT_LIBRARIES=$RT/libclang_rt.tsan_osx_dynamic.dylib \
  PYTHONPATH=<dir with sanitized .so> python prototype/native_l1_index/cpp/stress_py.py 16 2000
```

Limits on this Mac:

- **No leak checking.** LeakSanitizer is not supported on macOS arm64; with
  `ASAN_OPTIONS=detect_leaks=1` the process aborts at startup.
- **Python-level TSan covers only our code.** CPython is not instrumented,
  so TSan cannot see the GIL handoff. That does not matter here: everything
  the module does without the GIL touches only its own structures and the
  output `bytes` buffers it just allocated. The injected-race run confirmed
  that TSan still reports races inside the module when loaded into Python.
- SIP does not block `DYLD_INSERT_LIBRARIES` here, because uv's Python is
  not a system binary.

## Build cost

`setup.py build_ext --inplace` with `NO_GPU_EXT=1`, ninja. Each `setup.py`
invocation spends about 2–2.5 s of fixed overhead (importing torch, scanning
extensions).

| Build | Wall time |
|---|---|
| Clean build of all common extensions, including this one | 15.4 s / 16.4 s (two runs) |
| Clean build of this module only (objects deleted) | 5.2 s |
| Incremental, one-line change in `l1_index.cpp` | 2.7 s (1 TU) |
| Incremental, one-line change in `pybind.cpp` | 5.0 s (1 TU) |
| Incremental, one-line change in `l1_index.h` | 5.2 s (2 TUs) |
| Direct compiler time: `l1_index.cpp` / `pybind.cpp` (`-O3 -g`) | 0.57 s / 2.64 s |

`pybind.cpp` dominates because of the pybind11 headers.

## Size

| Item | Value |
|---|---|
| `l1_index.h` | 166 lines (105 code) |
| `l1_index.cpp` | 322 lines (271 code) |
| `pybind.cpp` | 228 lines (199 code) |
| Module total | 716 lines (575 code, excluding blank and comment-only lines) |
| Test and stress code | `smoke.py` 143, `stress.cpp` 199, `stress_py.py` 92 |
| Built module | 330,776 bytes (`-O3 -g`); 234,824 bytes after `strip -x` |

## Build-system files changed

Only `setup_extensions/common_cpp.py`:

- `CommonExtSpec` gained `package` (`""` = top-level module; existing specs
  keep `"lmcache"`), `extra_cxx_flags` (used for `-std=c++20`; torch's
  `BuildExtension` adds `-std=c++17` only if no `-std=` flag is present), and
  `link_torch` (bug 1).
- A new spec registers `lmcache_l1_index_cpp`.

`setup.py`, `pyproject.toml` and requirements are unchanged: pybind11 comes
from torch's bundled headers, so no new build dependency is needed.

## pybind11 friction with this interface

- **Buffers.** `py::buffer::request()` asks for strides and format, so it
  would accept a strided `memoryview`. The contract wants "one contiguous
  read-only buffer", so I went to the raw C API (`PyObject_GetBuffer` with
  `PyBUF_SIMPLE`) with a small RAII wrapper (`ByteView`) to release the
  view.
- **Output `bytes` filled without the GIL.** pybind11 has no helper for an
  uninitialized `bytes`. I used `PyBytes_FromStringAndSize(nullptr, n)` +
  `reinterpret_steal` + `PyBytes_AS_STRING`, allocated *before*
  `gil_scoped_release`, so the native code writes straight into the result
  with no extra copy. This relies on two CPython details: n=1 with a NULL
  source returns a fresh object, not the cached one-byte singleton; and n=0
  returns the shared empty singleton, which is safe only because nothing is
  written to it.
- **GIL scoping is enforced by discipline only.** Creating or destroying any
  `py::object` inside a `gil_scoped_release` block compiles and then
  crashes or corrupts at runtime. Each binding is ordered by hand: validate
  → allocate outputs → release → native work → reacquire → return. PyO3's
  `allow_threads` checks part of this at compile time (the `Ungil` bound).
- **Integer conversion errors are `TypeError`, not `ValueError`.** Arguments
  are typed `int64_t`, so a Python int outside int64 (for example
  `prefix_id = 2**64`) raises pybind11's `TypeError` before my
  `ValueError` checks run. Negative `prefix_id` and `read_locks < 1` do get
  `ValueError`.
- **Torch coupling.** The repo's extension path is torch's `cpp_extension`,
  which links libtorch by default (bug 1); pybind11 itself is not a declared
  build dependency, so the headers come from `torch/include`.
- Fine: `py::arg("read_locks") = 1` for defaults, `py::value_error` maps to
  `ValueError`, and `std::invalid_argument` was not needed in the binding.

## Quick scaling check (not the official benchmark)

`scale.py` / `scale2.py` (scratch, not committed): 1M resident keys,
`hash_len = 32`, 256-key batches, Python threads, M keys/s. Each figure is
one run, so it is noisy.

| Workload | Version | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|---|
| `reserve_read` + `finish_read` | per-key lock | 13.1 | 17.1 | 18.4 | 18.4 |
| `reserve_read` + `finish_read` | **grouped by shard (final)** | 11.2 | 24.7 | 32.6 | 32.6 |
| `unsafe_read` | per-key lock | 8.9 | 13.9 | 18.9 | 21.7 |
| `unsafe_read` | **grouped (final)** | 12.1 | 23.0 | 42.2 | 36.0 |
| `touch` | per-key lock | 8.4 | 12.4 | 15.4 | 13.8 |
| `touch` | **grouped (final)** | 9.9 | 17.8 | 32.6 | 35.7 |

I also tried 256 shards with grouping: better at 8 threads (`touch` 44.5)
but worse at 1 thread (7.7), because each 256-key batch then takes about
160 locks instead of 64. I kept 64 shards. Python-side per-call overhead
and the GIL-held loop in the driver probably cap the 8-thread numbers.

## Interface points I found ambiguous

1. **"Keys within one batch are processed in order."** I read this as "a
   duplicated key sees its earlier occurrence". The implementation visits
   keys shard by shard, so a *concurrent* observer can see key j updated
   before key i < j. The contract already says a batch is not atomic, but a
   strict reading of "in order" would forbid this. Single-threaded behaviour,
   including the LRU order (key i is used before key i+1), is exactly
   in-order.
2. **`finish_write` on a key that is already resident** returns
   `KEY_NOT_EXIST`, following "when the key is not staged".
   `KEY_IN_WRONG_STATE` would also have been plausible. The testbed expects
   `KEY_NOT_EXIST`.
3. **Integer ranges.** No range is stated for `prefix_id`, `kv_rank`,
   `read_locks` or `max_count`. Values outside int64 give `TypeError` (see
   above). Lock counts saturate at 2^64−1 rather than overflow.
4. **Eviction cost with many read-locked keys at the LRU head** is not
   bounded by the contract. Locked entries stay in the LRU list, and every
   `evict` walks past them. Taking them out of the list while locked would
   need a rule for where they go back when unlocked, which the contract does
   not give.

## Possible next steps (not done)

- Store chunk hashes of up to 32 bytes inline. libc++ `std::string` keeps 22
  bytes inline, so 32-byte hashes cost a second heap allocation per key.
- Try a spinlock or `os_unfair_lock` in place of `std::mutex` for the shard
  locks, to cut macOS kernel time under contention.
- Measure on Linux, where glibc mutexes and the futex path behave
  differently.
