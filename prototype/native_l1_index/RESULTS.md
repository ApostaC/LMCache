# Native L1 index: Python vs C++ vs Rust

Three implementations of [`interface.py`](interface.py), measured on
2026-11-25 at branch head `20de3b6d7` (C++ `2d71d0b4a`, Rust `4442dafad`,
testbed `620f722d8`):

- **python**: `BaselineL1Index` ([`baseline.py`](baseline.py)), today's code
  path: `DramL1Manager`, real `ObjectKey`s, the production LRU policy.
- **cpp**: `lmcache_l1_index_cpp` (pybind11), see [`cpp/DEVLOG.md`](cpp/DEVLOG.md).
- **rust**: `lmcache_l1_index_rs` (PyO3), see [`rust/DEVLOG.md`](rust/DEVLOG.md).

## Summary

- **Against Python, both native modules are 14x to 240x faster per call.**
  Full GC drops from 1.76 s to 1.6 ms, and peak RSS from 3.2 GiB to 0.3 GiB.
  Python does not scale with threads at all; both native modules do.
- **C++ and Rust are not within noise of each other on this machine.** Rust
  is ahead on every method except `finish_write`, where C++ is 14 % faster.
  The gaps fall in two groups:
  - **Reads (`reserve_read`, `unsafe_read`, `finish_read`, `touch`):** Rust
    takes 0.57 to 0.61 of C++'s time single-threaded. At 16 threads the gap
    narrows to 10 to 14 % (read throughput 124 vs 109 and 135 vs 121 Mkeys/s).
  - **Writes and eviction (`reserve_write`, `evict`, the write workloads):**
    gaps of 3.7x to 5x. These come from data-structure choices, not the
    language. C++ heap-allocates a hash-map node plus a `std::string` per key:
    a 32-byte hash is longer than libstdc++'s 15-byte inline buffer. Its
    `evict` locks all 64 shards and merges their lists. Rust stores keys in
    per-shard slabs with the hash bytes inline, and evicts from a per-shard
    log. The C++ devlog already names inline hash storage as the next step.
    Either language can use either design.
- **Run-to-run noise** was within ±3 % for every native latency median and
  read-scaling point. The exception is Rust's overlapping-write runs at
  16 threads (62 to 87 Mkeys/s). Single-thread `finish_write` (C++ 0.036 ms,
  Rust 0.041 ms) is the closest pair, and the difference repeated in all
  three runs.
- **All three pass the contract suite** built from source on the server:
  158 passed, 4 xfailed (54 tests × 3). Both native modules passed all 54 on
  their first run. The 4 xfails are the baseline gaps listed below.

## Setup

| | |
|---|---|
| Host | ali-h200-24, 2× Intel Xeon Platinum 8480C (56 cores per socket, HT on), Linux 5.10 (Alibaba Cloud Linux 3) |
| Pinning | `numactl --physcpubind=24-55 --membind=0`: 32 physical cores of NUMA node 0, their HT siblings left idle |
| GPUs | None. CPU-only torch, `CUDA_VISIBLE_DEVICES=""` |
| Python | 3.12.16 (uv standalone build; the distro Python adds `-D_GLIBCXX_ASSERTIONS` to extension builds, so it was not used) |
| C++ build | gcc 12 (`gcc-toolset-12`), `-O3 -std=c++20`, ninja, via `setup.py build_ext --inplace` with `NO_GPU_EXT=1` |
| Rust build | rustc 1.100.0, `maturin build --release` (thin LTO, 1 codegen unit) |
| Workload | `bench/bench_l1_index.py all` with defaults: 1,000,000 resident objects, 1,000 keys per call, 300 calls per method, 32-byte hashes, 1/2/4/8/16 threads for 2 s each |
| Repeats | 3 full runs. Tables show the median over runs; ranges are min to max over the runs |
| Other load | Load average 3 to 17 on 224 CPUs during the runs (other users' jobs, about 2 cores of monitoring agents), all outside the pinned cores as far as `top` showed |

Raw results: [`bench/results/run{1,2,3}/`](bench/results) (one JSON per
implementation plus a `summary.md` per run) and `bench/results/bench.log`.

## Latency per call, 1,000 keys

Median / p90 in ms. The range is the min to max of the per-run medians.

| method | python | cpp | rust | cpp vs python | rust vs python | rust / cpp time |
|---|---|---|---|---|---|---|
| `reserve_write` | 9.94 / 10.20 (9.93–9.99) | 0.350 / 0.367 (0.338–0.354) | 0.066 / 0.071 (0.065–0.069) | 28x | 149x | 0.19 (0.19–0.21) |
| `finish_write` | 8.57 / 8.73 (8.45–8.58) | 0.036 / 0.038 (0.036–0.036) | 0.041 / 0.047 (0.041–0.041) | 238x | 210x | 1.14 (1.13–1.14) |
| `reserve_read` | 6.74 / 7.05 (6.73–6.78) | 0.117 / 0.151 (0.114–0.119) | 0.070 / 0.080 (0.069–0.075) | 58x | 96x | 0.59 (0.59–0.66) |
| `unsafe_read` | 5.10 / 5.27 (5.10–5.15) | 0.037 / 0.050 (0.037–0.038) | 0.021 / 0.022 (0.021–0.021) | 138x | 241x | 0.57 (0.57–0.57) |
| `finish_read` | 4.74 / 4.85 (4.70–4.75) | 0.037 / 0.050 (0.037–0.037) | 0.021 / 0.022 (0.021–0.021) | 129x | 228x | 0.57 (0.56–0.58) |
| `touch` | 4.54 / 4.67 (4.53–4.54) | 0.109 / 0.141 (0.107–0.112) | 0.067 / 0.077 (0.066–0.071) | 42x | 68x | 0.61 (0.59–0.66) |
| `evict` | 7.24 / 7.39 (7.23–7.27) | 0.519 / 0.551 (0.497–0.521) | 0.142 / 0.149 (0.142–0.145) | 14x | 51x | 0.27 (0.27–0.29) |

The Python numbers are lower than the earlier profile (`reserve_write`
23.9 ms there, 9.9 ms here; `unsafe_read` 6.07 ms there, 5.10 ms here). That
profile ran under a profiler on a different setup, and this run adds the
production LRU listener, so the two are not directly comparable.

## Fill, memory and garbage collection

| | python | cpp | rust |
|---|---|---|---|
| Fill 1M keys (keys/s) | 34,700 | 1,780,000 | 3,370,000 |
| Peak RSS of the process after fill | 3,157 MiB | 303 MiB | 303 MiB |
| Full `gc.collect()` with the index populated | **1,762 ms** | 1.6 ms | 1.6 ms |
| Objects tracked by the GC | 14,228,611 | 14,316 | 14,292 |

The native processes never import torch or LMCache. Their RSS is the
interpreter, the 32 MB of benchmark hash material and the index itself. The
GC pause matches the earlier profile (1.2 to 1.9 s); with a native index it
disappears, because the index holds no Python objects.

## Thread scaling, total Mkeys/s

Median over 3 runs (min to max). `read` = `reserve_read` + `unsafe_read` +
`finish_read` per batch. `write` = `reserve_write` + `finish_write` of new
keys plus `evict` of as many as were admitted. In `overlapping` writes, all
threads race for the same keys, and a lost key counts as handled.

| workload | keys | impl | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| read | disjoint | python | 0.177 | 0.168 | 0.170 | 0.087 | 0.172 |
| read | disjoint | cpp | 14.5 (14.4–14.7) | 21.8 (21.0–22.0) | 40.9 (40.5–41.8) | 68.9 (67.9–69.3) | 109 (108–110) |
| read | disjoint | rust | 26.5 (26.5–26.7) | 39.1 (35.8–39.4) | 57.4 (56.1–58.1) | 85.0 (84.7–85.6) | 124 (124–124) |
| read | overlapping | python | 0.192 | 0.180 | 0.077 | 0.179 | 0.180 |
| read | overlapping | cpp | 15.4 (15.3–15.5) | 27.2 (26.8–27.2) | 47.2 (47.1–47.6) | 74.4 (74.3–75.5) | 121 (121–121) |
| read | overlapping | rust | 30.7 (30.6–31.1) | 40.8 (40.3–42.7) | 60.5 (60.4–60.9) | 90.5 (89.5–91.1) | 135 (133–137) |
| write | disjoint | python | 0.059 | 0.110 | 0.118 | 0.056 | 0.113 |
| write | disjoint | cpp | 3.08 (3.05–3.15) | 3.78 (3.70–3.93) | 3.78 (3.74–3.80) | 3.68 (3.64–3.77) | 3.63 (3.61–3.65) |
| write | disjoint | rust | 11.6 (11.4–11.6) | 12.0 (11.6–12.7) | 11.9 (11.9–12.1) | 13.8 (13.6–13.9) | 14.7 (14.1–14.7) |
| write | overlapping | python | 0.118 | 0.065 | 0.168 | 0.189 | 0.081 |
| write | overlapping | cpp | 3.20 (3.11–3.20) | 4.46 (4.41–4.56) | 7.69 (7.68–7.74) | 14.1 (13.9–14.2) | 26.3 (25.8–26.6) |
| write | overlapping | rust | 9.19 (9.14–9.24) | 16.1 (15.8–16.5) | 27.7 (27.6–27.7) | 49.8 (49.5–50.1) | 72.3 (61.6–87.5) |

- **Python** stays between 0.06 and 0.19 Mkeys/s whatever the thread count:
  the manager holds one global lock and the GIL serializes the rest. The dips
  (for example read overlapping at 4 threads) repeat in every run with a
  narrow range. They are most likely full GC passes (1.8 s each) landing
  inside a 2 s window; the workload is deterministic, so the GC lands at the
  same point each time.
- **Reads** scale 7.5x (C++) and 4.7x (Rust) from 1 to 16 threads. Rust
  starts higher, and the gap narrows to 10 to 14 % at 16 threads.
- **Disjoint writes** barely scale in either module: C++ stays flat at about
  3.7, Rust goes from 11.6 to 14.7. Every round removes and inserts 1,000
  keys per thread, and in this workload each thread's evictions take the
  globally oldest keys, which other threads' shards hold. That makes the
  workload serialize on eviction. C++'s flat line is probably also per-key
  `malloc`/`free`; I did not profile it.
- **Overlapping writes** scale better because most racing threads lose the
  `reserve_write` and do little further work.

## Development cost (from the two DEVLOGs)

Mac numbers come from the devlogs (Apple M4 Pro, Apple clang 17 / rustc
1.100.0). Linux numbers were measured on the benchmark server for this report.
I spot-checked the line counts against the merged source with a simple
non-blank, non-comment count and got the same figures within 5 %.

| | C++ (pybind11) | Rust (PyO3) |
|---|---|---|
| Core code, non-blank non-comment lines | 376 (`l1_index.h` 105 + `l1_index.cpp` 271) | 493 (`index.rs`) |
| Python binding | 199 (`pybind.cpp`) | 143 (`lib.rs`) |
| Total module | **575** | **636** |
| Native test code | `stress.cpp` 199 (sanitizer harness) | `index/tests.rs` 148 (6 `cargo test` tests) |
| `unsafe` (Rust) / hand-managed sites (C++) in the index | 3 mutex lock sites (RAII guards), 3 atomic memory-ordering decisions, 10 GIL-released regions whose ordering (validate, allocate outputs, release, work, reacquire) is checked by nothing but review, raw CPython buffer / `bytes` API (`PyObject_GetBuffer`, `PyBytes_FromStringAndSize` + `reinterpret_steal`) | **0 `unsafe`**; 6 lock sites (RAII guards); 10 `allow_threads` regions, where the compiler checks that no Python object crosses into the GIL-free closure |
| `unsafe` outside the index | none | TTLLock probe only: 6 `unsafe` blocks + 2 `unsafe impl` (`Send`, `Sync`), each with a `SAFETY:` comment |
| Clean build, Mac | 5.2 s module only; 15.4–16.4 s with all common extensions | 7.8 s `maturin build --release` (8.2 s with the probe); 6.1 s `cargo build --release` |
| Clean build, Linux server | 11.3 s module only; 47.6 s with all common extensions | 10.0 s `maturin build --release` (crates already downloaded); 8.7 s `cargo build --release` |
| Incremental build after a one-line change, Mac | 2.7 s (`l1_index.cpp`), 5.0 s (`pybind.cpp`), 5.2 s (`l1_index.h`) | 2.2–3.1 s (`maturin`), 1.0 s (`cargo build`), 0.2 s (`cargo check`) |
| Incremental build, Linux server | 3.7 s (`l1_index.cpp`), 11.3 s (`pybind.cpp` or `l1_index.h`) | 3.4 s (`maturin`, `index.rs`) |
| Artifact, Linux | 6.34 MB unstripped (`-g`), 260 KB after `strip -x` | 680 KB unstripped, 530 KB after `strip -x`; one abi3 wheel (295 KB) for every CPython ≥ 3.10 |
| Artifact, Mac | 331 KB, 235 KB stripped | 630 KB `.so`, 270 KB wheel |
| Runtime dependencies | libstdc++ only (does not link libtorch after bug 1 below) | libstdc++ (from the probe) only |
| New build dependencies | none (pybind11 headers come from torch) | Rust toolchain (on neither the Mac nor the server; installs in under a minute), maturin; crates pyo3 0.24, hashbrown 0.15, foldhash 0.1, parking_lot 0.12, cc (34 crates in the tree) |
| Build-system files changed | 1 existing file modified: `setup_extensions/common_cpp.py` (+49/−13; new `package`, `extra_cxx_flags`, `link_torch` spec fields) | 0 existing files modified; 6 new files under `rust/l1_index/` (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `build.rs`, `.cargo/config.toml`, `.gitignore`). Not yet wired into `setup.py` or the pre-commit Rust hooks |
| Contract suite (54 tests), first run | 54 passed | 54 passed |
| Sanitizers | TSan, ASan and UBSan clean on the C++ harness and through Python (macOS; no LeakSanitizer on arm64) | not needed for the index (no `unsafe`); not run |

### Bugs and what caught them

| # | C++ | Caught by | Rust | Caught by |
|---|---|---|---|---|
| 1 | Module would not import without torch: `CppExtension` linked libtorch, libc10 and friends although the code uses none of them | first import | Plain `cargo build` failed to link on macOS without `-undefined dynamic_lookup` | linker |
| 2 | Stress harness released other threads' read locks (test bug) | code reading before the first run | Wrong bound in its own unit test (test bug) | `cargo test` |
| 3 | Per-key shard locking did not scale (1.4x at 8 threads); fixed by locking each shard once per batch | ad-hoc scaling check | Per-shard linked-list LRU did not scale; replaced by an append log with lazy deletion | ad-hoc scaling example |
| 4 | Deliberately removed a lock: the compiler accepted it silently | TSan (data race reported in the harness and through Python) | Two style lints (`manual_is_multiple_of`, `chunks_exact_to_as_chunks`) | clippy `-D warnings` |
| 5 | none | | Lost-update race in the **existing** C++ `TTLLock::lock()` (expired path: CAS on the expiry, then a separate store of `counter = 1`); reproduced in 2 of 800,000 trials. Can let a read-locked key in `BaseL1Manager` be evicted. Not fixed here (`csrc/` was out of scope) | reading `ttl_lock.cpp` while writing the Rust probe, then `examples/ttl_race.rs` |
| — | No compile errors, no `-Wall -Wextra` warnings | | No compile or borrow-checker errors on the first compile; the borrow checker shaped two patterns up front | |

Neither devlog reports a correctness bug in the index itself that only
showed up at runtime. Both teams' performance bugs were found by scaling
measurements, which no compiler or sanitizer would catch.

### Rust probe: calling existing C++ from Rust

The Rust session's second task was to call existing LMCache C++ code from
Rust. The intended target, the L1 memory manager's `AddressManager`
(`lmcache/v1/memory_management.py`), turned out to be pure Python (a
`SortedList` under a `threading.Lock`), so it had no C++ to wrap. The probe
therefore wraps `TTLLock` (`csrc/lmcache_native/ttl_lock.{h,cpp}`) instead:
the smallest C++ class in `csrc/lmcache_native/`, and the one `BaseL1Manager`
uses for every object's read and write lock. It took a 23-line `extern "C"`
shim, a 19-line `build.rs` using the `cc` crate, 6 hand-written declarations
and a safe owning wrapper, in about 15 minutes. Writing that wrapper's
thread-safety test is what found Rust bug 5. The devlog estimates a
NIXL-sized API at 50 to 100 times this surface, with callbacks and ownership
rules that the compiler cannot check.

## Contract tests the baseline does not pass

The suite runs 54 tests per implementation. The Python baseline passes 50.
The other 4 are strict xfails marked `baseline_gap`, each caused by a gap
listed in the `baseline.py` docstring:

| Test | Why the baseline fails it |
|---|---|
| `test_evict_order_within_a_batch_follows_key_order` | Gap 7: `LRUEvictionPolicy` inserts a batch in reverse, so the last key of a batch is evicted first. This is deliberate in production: a later chunk is useless without its prefix. The interface processes keys in order, so the first key is least recently used. |
| `test_duplicate_key_in_reserve_write_sees_first_occurrence` | Gap 6: `BaseL1Manager` returns results as a dict keyed by `ObjectKey`, so a repeated key collapses to one result. Here the key is staged twice (`[SUCCESS, SUCCESS]` instead of `[SUCCESS, KEY_NOT_WRITABLE]`), leaking the first buffer. |
| `test_duplicate_key_in_finish_write_sees_first_occurrence` | Gap 6: the second occurrence's result overwrites the first, so both report `KEY_NOT_EXIST`. |
| `test_duplicate_key_in_finish_read_sees_first_occurrence` | Gap 6: same collapse; both occurrences report `KEY_IN_WRONG_STATE`. |

Gap 7 is a design difference, not a defect: if the native index replaces the
Python path, someone has to decide which of the two LRU orders within a batch
LMCache wants. Gap 6 is a latent issue in today's manager, but production
callers do not send duplicate keys in one batch.

## Not covered

- One machine (x86_64 Linux) for the benchmark. The devlogs' Mac numbers
  are informal and single-run.
- No profile of why C++ disjoint writes stay flat; the allocator explanation
  above is an inference.
- Neither native module tried the other's data structures, so this run
  cannot separate language from design on the write path. To compare the
  languages alone, port Rust's slab + inline-hash layout to C++ (or the
  reverse) and rerun `bench/bench_l1_index.py all`.
