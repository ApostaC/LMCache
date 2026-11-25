# Rust L1 index: development log

Prototype of `L1IndexProtocol` (`prototype/native_l1_index/interface.py`) in
Rust with PyO3, as `lmcache_l1_index_rs.L1Index`, plus a Rust-to-C++ call
probe. Crate: `rust/l1_index/`. Written as the work happened on 2026-11-24.

Machine: Apple M4 Pro (14 cores: 10 performance, 4 efficiency), macOS 15.3,
rustc/cargo 1.100.0, maturin 1.16.0, CPython 3.12 (uv). Laptop timings are
noisy: repeated runs of the same benchmark vary by about ±20 %.

## Timeline and bugs

Each entry: what went wrong, and what caught it.

0. **No Rust toolchain on the Mac** (environment). Installed rustup into an
   isolated scratch directory (`RUSTUP_HOME`/`CARGO_HOME`, `--no-modify-path`,
   minimal profile + rustfmt + clippy), under a minute. A C++ toolchain
   (Apple clang) was already there, so this is a cost C++ doesn't pay on a
   fresh developer machine.
1. **Plain `cargo build` failed to link on macOS** (caught by: linker).
   A cdylib that uses `pyo3/extension-module` leaves the libpython symbols
   undefined, and Apple's `ld` rejects that unless it gets
   `-undefined dynamic_lookup`. maturin passes the flag, but plain cargo does
   not. Fixed with `rust/l1_index/.cargo/config.toml`, the setup PyO3
   documents. `rust/raw_block` never hit this because it builds only on Linux
   (io-uring).
2. **Compiler and borrow checker: no errors on the first compile** of the
   index core (about 500 lines) or the PyO3 layer. The borrow checker shaped the
   code before it compiled: closures passed to `HashTable::find` and
   `insert_unique` read `self.slots` while the table is borrowed, so the code
   binds the fields separately first (`let slots = &self.slots;`).
   `Shard::compact` takes the deque out with `mem::take`, because `retain`'s
   closure needs `&self`. I wrote both patterns up front from experience; a
   newcomer to Rust would likely meet them as E0502 errors.
3. **Wrong bound in my own test** (caught by: `cargo test`).
   `freed_slots_are_reused_without_stale_matches` asserted
   `slots <= 100 + NUM_SHARDS` after five rounds of 100 *different* keys. But
   each shard's slab grows to its peak load over all rounds, which is more
   than that bound allows (197 slots). The code was right and the test was
   wrong. Rewrote it to reuse the same keys each round, so exactly 100 slots
   is required.
4. **clippy `manual_is_multiple_of`** on `len % hash_len != 0` (caught by:
   clippy `-D warnings`). This is a new lint in recent clippy; a style fix.
5. **clippy `chunks_exact_to_as_chunks`** in a test helper (caught by:
   clippy `--all-targets`). Style fix.
6. **LRU design did not scale with threads** (caught by: a throwaway
   pure-Rust scaling example, `examples/scale.rs`). The first version kept an
   intrusive doubly linked LRU list per shard. Every "mark most recently used"
   unlinked the slot (random reads of `prev` and `next`) and relinked it at
   the shard's tail, a cache line that every thread writes. Workload: 1M
   resident keys, 256-key batches of `reserve_read` + `finish_read`:

   | threads | linked list | no LRU update (upper bound) | append log (final) |
   |---|---|---|---|
   | 1 | 36 | 54 | 30 / 43 / 39 |
   | 2 | 45 | 78 | 50 / 55 / 57 |
   | 4 | 66 | 122 | 70 / 77 / 80 |
   | 8 | 52 | 168 | 104 / 99 / 104 |

   (M key-ops/s; the final column is three runs.) Changing the shard count
   (16, 64, 256, 1024) did not fix it: 1024 shards reached 85 at 8 threads
   but fell to 20 at 1 thread. Replaced the list with a per-shard append log
   with lazy deletion (see Design). The final design still loses 40 % against
   no LRU at 8 threads; the rest is the shared log tail and the mutex line of
   each shard.
7. **Possible lost update in the existing C++ `TTLLock::lock()`** (caught
   by: reading `csrc/lmcache_native/ttl_lock.cpp` while writing the probe
   test; confirmed by `examples/ttl_race.rs`). On the expired path it CASes
   `expiration_ms_` and *then* stores `counter_ = 1`. A second `lock()` that
   runs between the two sees an unexpired TTL and increments the counter
   from 0 to 1, and the store then overwrites that increment. Two locks and
   one unlock then leave the lock reported free. Reproduced in 2 of 800,000
   two-thread trials on fresh locks. In `BaseL1Manager` this would let a key
   whose read lock was lost be evicted during a read. It is not fixed here
   (`csrc/` is out of scope); reported as a follow-up.

No bug was caught by the Python smoke script: it passed on its first run,
and again after the LRU rewrite.

8. **Contract suite: 54 passed on the first run.** The testbed session's
   `prototype/native_l1_index/tests` (commit 620f722d8, run with `-k rust`)
   was run against the final wheel in a throwaway venv, with no changes
   needed. It finished in 0.11 s. The C++ module also passes all 54 at that
   commit, per its session's note.
8b. **isort relabeled one import in `smoke.py`** at commit time (`interface`
   is imported through a `sys.path` insert, so isort files it under
   "Third Party"). Caught by the pre-commit hook; a cosmetic fix.

## Design

- **Sharding.** 64 shards, each a `parking_lot::Mutex<Shard>` aligned to
  128 bytes. A key's shard comes from bits 32..38 of its 64-bit foldhash
  hash. hashbrown uses the low bits for the bucket and the top 7 for the
  control tag, so taking either end would cluster a shard's keys.
- **Hash once.** Each key is hashed once per call (`prefix_id`, `kv_rank`,
  chunk bytes). That one hash picks the shard, probes hashbrown's raw
  `HashTable<u32>` (no rehash; the hash is stored in the slot for resizing),
  and is never recomputed.
- **Batch.** The keys are bucketed by shard with a stable counting sort, and
  each touched shard is locked once per batch. Keys keep batch order within a
  shard, so a duplicated key sees its earlier occurrence. A single-key batch
  skips the sort.
- **Storage.** Each shard has a slab of fixed-size slots (handle, state,
  read locks, tick, prefix id, rank, hash) plus a parallel byte vector with
  `hash_len` bytes per slot, so a key costs no heap allocation of its own.
  Freed slots go on a free list.
- **LRU.** Ticks come from one global `AtomicU64`. A batch reserves `n`
  ticks with one `fetch_add`, and key `i` uses `base + i`, so batch order is
  LRU order. Each shard keeps a deque of `(tick, slot)` sorted by tick. A
  touch writes the tick into the slot and appends an entry (a sorted insert
  from the back, which is a plain push unless batches race). Entries whose
  tick no longer matches their slot are stale. `evict` skips them, and
  `compact` drops them once the log exceeds `2 × resident + 64` entries
  (amortized O(1) per touch, at most 32 extra bytes per key).
- **evict** runs in rounds. It locks each shard in turn and copies out up to
  `per` of that shard's oldest unlocked live entries. A shard holding more
  sets `limit` to the tick of the first entry it held back. Only candidates
  older than the smallest `limit` are certainly globally oldest, so the round
  takes those (at most `max_count`), and a second pass removes each one under
  its shard lock after checking it is still resident, has the same tick and
  holds no read lock. The result is exact with a single caller (tested with
  1000 keys over 64 shards, evicted in uneven pieces). With racing callers a
  key touched in between survives, which the contract allows.
- **GIL.** Every method, including the two counters, runs inside
  `allow_threads`. Inputs are `&[u8]` borrowed from `bytes`. `bytes` is
  immutable, so no copy is needed and no other thread can change the buffer
  while the GIL is released.

## Measurements

| what | value |
|---|---|
| clean `maturin build --release` (deps + C++ probe) | 7.8 s (8.2 s with probe) wall, 12–14 s CPU |
| clean `cargo build --release` | 6.1 s |
| incremental after one-line Rust change: `maturin build --release` | 2.2–3.1 s |
| same: `cargo build --release` (thin LTO, 1 CGU) | 1.0 s |
| same: `cargo check` | 0.2 s |
| one-line change in the C++ shim: `maturin build --release` | 3.1 s |
| wheel | 270 KB (`cp310-abi3-macosx_11_0_arm64`), `.so` 630 KB unstripped |
| abi3 | yes, `abi3-py310`: one wheel for every CPython ≥ 3.10 |
| dependencies | pyo3 0.24, hashbrown 0.15, foldhash 0.1, parking_lot 0.12 (build: cc); 34 crates in the tree |

Lines of code (non-blank, non-comment):

| file | lines |
|---|---|
| `src/index.rs` (core) | 493 |
| `src/lib.rs` (PyO3 layer) | 143 |
| `src/index/tests.rs` | 148 |
| `src/probe.rs` (probe, incl. its test) | 92 |
| `cpp/ttl_lock_ffi.cpp` (probe shim) | 23 |
| `build.rs` | 19 |
| `examples/scale.rs`, `examples/ttl_race.rs` (throwaway) | 49 + 25 |
| `prototype/native_l1_index/rust/smoke.py` | 92 |

- **`unsafe` in the index: 0.** All of `unsafe` is in the probe: 6 `unsafe`
  blocks (one per FFI call) and 2 `unsafe impl` (`Send`, `Sync` for the
  wrapper), each with a `SAFETY:` comment.
- **Hand-managed lock sites: 6**, all in `src/index.rs`. Two are on the prefix
  `RwLock` (`read`, then `write` on a miss) and four on shard mutexes
  (single-key path, batch path, evict collect, evict remove). Every one is an
  RAII guard released at end of scope; there is no manual unlock.
- **Python scaling** (same workload through the module, 1/2/4/8 threads):
  32 / 36 / 40 / 32 M key-ops/s, against 39 / 57 / 80 / 104 for the pure-Rust
  run. With the GIL released inside each call, what remains is CPython's GIL
  handoff around every call plus the Python loop itself. Any native module
  behind this interface pays that cost, whatever its language.
- evict at 1M resident keys: `evict(1000)` 0.12–0.21 ms; `evict(1)` 2–14 µs,
  higher right after a read-heavy phase while it drops stale log heads.

## Build-system files

All new; no existing file was changed.

- `rust/l1_index/Cargo.toml`: crate metadata, `cdylib` + `rlib` (the rlib
  lets `examples/` link the core), `extension-module` default feature as in
  `rust/raw_block`, `abi3-py310`, release profile with thin LTO.
- `rust/l1_index/Cargo.lock`: committed, as for `rust/raw_block`.
- `rust/l1_index/pyproject.toml`: maturin backend, module name.
- `rust/l1_index/.cargo/config.toml`: macOS `-undefined dynamic_lookup`
  (bug 1).
- `rust/l1_index/build.rs`: compiles the C++ probe with the `cc` crate.
- `rust/l1_index/.gitignore`: `target/`.

Not done: the `rust-fmt`/`rust-clippy` hooks in `.pre-commit-config.yaml`
only cover `rust/raw_block`. A merged crate would need its own entries, but
the prototype will not be merged, so I left them alone. The sdist would not
contain `../../csrc`, so only wheels built from a repo checkout work.

Commands, from `rust/l1_index/` with `PYO3_PYTHON` set to the venv Python:
`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
`cargo test --no-default-features` (6 tests), and
`maturin build --release -i <venv python>`.

## PyO3 friction for this interface

- **The macOS link flags** (bug 1) are a PyO3-specific trap that pybind11
  users never meet, because setuptools links the extension itself.
- **`cargo test` needs `--no-default-features`**, so the test binary links
  libpython instead of the extension-module stub. That means two clippy runs
  to cover both configurations. The convention is inherited from
  `rust/raw_block`.
- **Argument types.** `prefix_id` has to be taken as `&PyAny` and converted
  by hand, so that a negative or out-of-range id raises `ValueError` ("unknown
  prefix_id") rather than PyO3's `OverflowError`. `kv_rank` and `read_locks`
  are `i64`, so ints beyond 64 bits raise `OverflowError`. The contract does
  not cover that case.
- **Buffer protocol.** `&[u8]` accepts only `bytes`. Accepting `memoryview`
  or `bytearray` would mean `PyBuffer` (limited API only from 3.11, so
  `abi3-py311`) and a copy, because a writable buffer may change while the
  GIL is released. I kept `bytes`, matching the type hints.
- **Return values** are built as `Vec<u8>` and copied into `PyBytes` after
  the GIL comes back. `PyBytes::new_with` could fill in place, but only with
  the GIL held. The copy is 9 bytes per key, which is noise next to hashing.
- **`allow_threads` with abi3** needs the closure to be `Send` (`Ungil` is
  `Send` without nightly). `&Index` is `Send` because `Index` is `Sync`, and
  `#[pyclass(frozen)]` gives `&self` with no runtime borrow flag. This was
  pleasant: the compiler checks that nothing touching Python objects crosses
  into the GIL-free region.
- Default arguments (`read_locks = 1`) need `#[pyo3(signature = ...)]`, a
  small step beyond pybind11's `py::arg(...) = 1`.

## Part 2: calling existing C++ from Rust

**Target.** The L1 memory manager's address manager, `AddressManager` in
`lmcache/v1/memory_management.py`, is pure Python: a `SortedList` of free
blocks under a `threading.Lock`. It has no C++ implementation under `csrc/`,
so there was nothing to wrap. Following the fallback, I took the smallest
C++ class in `csrc/lmcache_native/`: `TTLLock` (`ttl_lock.h`/`.cpp`, 185
lines). `BaseL1Manager` uses it for every object's read and write lock, so it
is on the same path the index serves.

**What it took** (no existing C++ file changed):

- `cpp/ttl_lock_ffi.cpp`: 23 lines of code. It declares an opaque
  `struct lmc_ttl_lock` and six `extern "C"` functions (new, free, lock,
  unlock, is_locked, reset), all `noexcept`. Construction uses
  `new (std::nothrow)`, so an allocation failure returns null instead of
  unwinding into Rust, which would be undefined behavior.
- `build.rs`: 19 lines, plus one build dependency (`cc`). It compiles the
  shim and `csrc/lmcache_native/ttl_lock.cpp` as C++17 into a static
  library, and emits `rerun-if-changed` for the shim, `ttl_lock.cpp` and
  `ttl_lock.h`. libc++ linking was automatic.
- `src/probe.rs`: an `extern "C"` block with 6 hand-written declarations, an
  opaque `#[repr(C)]` zero-size type, and an owning wrapper (`NonNull`, `Drop`
  frees). 6 `unsafe` blocks and 2 `unsafe impl` (`Send`, `Sync`, justified by
  `TTLLock` being all atomics). Callers see a safe API.
- Result: `lmcache_l1_index_rs.ttl_lock_probe()` returns
  `[False, True, True, True, False, True, False]` and about 18 ns per
  lock + unlock pair. That time is dominated by `steady_clock::now()` and the
  seq_cst CASes; the calls are not inlined across the language boundary
  (thin LTO does not reach into `cc` objects without linker-plugin LTO). The
  cargo test hammers the lock from 4 threads.
- Total time: about 15 minutes, nearly all of it on the API mapping. The
  build config worked the first time.

**What changes for a larger C++ API such as NIXL:**

- **The shim grows with the API, by hand.** `TTLLock` has 4 methods taking
  and returning scalars. NIXL's agent API takes and returns `std::string`,
  `std::vector`, descriptor lists, maps of backend parameters and status
  enums, and owns objects whose lifetimes are tied together (agent →
  backend → registered memory → transfer request). Each of those needs a C
  representation: (pointer, length) pairs, out-parameters, explicit
  create/destroy pairs, and status codes in place of exceptions. Ownership
  rules that C++ leaves implicit must be written down so the Rust wrapper
  can encode them (lifetimes, or `Arc` parent handles).
- **Tooling.** `bindgen` can generate the Rust side of a C header (it would
  replace the 6 hand-written declarations here), but not the C++-to-C shim.
  `cxx` generates both sides for a typed subset (`String`, `Vec`,
  `UniquePtr`, `SharedPtr`), at the cost of a bridge module and a
  `cxx-build` step. `autocxx` tries to wrap headers directly but struggles
  with templates and heavy STL use. My understanding is that NIXL already
  ships a C-style wrapper with Rust bindings in its repository; that is the
  shape this probe has, at roughly 50–100 times the surface.
- **Linking.** `TTLLock` compiles from source in milliseconds. NIXL is a
  prebuilt shared library with plugins loaded at run time (UCX, GDS) and its
  own dependencies (UCX, etcd client, abseil). The build would locate it
  through `pkg-config` or an environment variable, link it dynamically, and
  set an rpath; the wheel then depends on a matching system install. A C++
  extension has the same deployment problem, but pybind11 skips the shim
  layer entirely.
- **Threads and callbacks.** NIXL invokes notification callbacks from its
  own threads. Calling back into Rust needs `extern "C"` trampolines with a
  `void*` context, `catch_unwind` at the boundary (a Rust panic must not
  unwind into C++), and an audit of which C++ objects are `Send`/`Sync`.
  Every such claim is an `unsafe impl` that the compiler cannot check.

The probe also paid for itself in another way: writing the Rust
thread-safety test for `TTLLock` is what led to bug 7.

## Ambiguities in the interface

None blocked the work; this is how I resolved each one.

1. **"one contiguous read-only buffer" vs the type hint `bytes`.** I accept
   `bytes` only; `memoryview` and `bytearray` raise `TypeError`. If the
   testbed passes memoryviews, the module needs `PyBuffer` plus a copy.
2. **Invalid `prefix_id` types and values.** Negative, out-of-range or
   non-int ids all raise `ValueError` as an unknown prefix (a non-int could
   arguably be a `TypeError`).
3. **`finish_read` with `read_locks` greater than the locks held** returns
   `SUCCESS` and clamps the count to 0 ("never goes below zero"). Only a key
   that holds zero locks gets `KEY_IN_WRONG_STATE`.
4. **Integers beyond 64 bits** for `kv_rank`, `read_locks` and `max_count`
   raise `OverflowError`, not `ValueError`. `read_locks` counts saturate at
   2^64 − 1.
5. **Counters under concurrency.** `resident_count` and `staged_count` are
   relaxed atomic snapshots. While batches run on other threads, their sum
   can briefly disagree with the per-shard truth, by at most the keys
   currently changing.
6. **Handle 0.** The contract uses 0 for "no handle", but a caller may stage
   a real handle 0, which then reads back the same as a failure. Only the
   status byte disambiguates.
