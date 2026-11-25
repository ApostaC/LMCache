# Native L1 index prototype: testbed

Throwaway prototype comparing a C++ and a Rust implementation of the L1
object index against today's Python path. The contract is
[`interface.py`](interface.py).

| File | What it is |
|---|---|
| `baseline.py` | `BaselineL1Index`: the interface over a real `DramL1Manager` + `LRUEvictionPolicy`. Its docstring lists every gap to the interface. |
| `implementations.py` | Finds `python`, `cpp` (`lmcache_l1_index_cpp`) and `rust` (`lmcache_l1_index_rs`); a native module that does not import is skipped. |
| `tests/` | Contract tests, run against every importable implementation. |
| `bench/bench_l1_index.py` | Latency, GC and thread-scaling benchmark; one JSON per implementation plus `summary.md`. |

## Run the tests

From the repository root, in a venv with LMCache installed (`NO_GPU_EXT=1` is
enough) and the native modules importable:

```bash
python -m pytest -q prototype/native_l1_index/tests
```

Tests marked `baseline_gap` are strict xfails on `python` only; they must
pass on `cpp` and `rust`.

## Run the benchmark

```bash
# Full size: 1,000,000 objects, 1,000 keys per call, 300 calls, 1-16 threads.
python prototype/native_l1_index/bench/bench_l1_index.py all --out-dir prototype/native_l1_index/bench/results

# Quick check.
python prototype/native_l1_index/bench/bench_l1_index.py all --objects 200000 --calls 100 --scaling-seconds 1 --out-dir /tmp/l1-bench
```

`bench_l1_index.py --help` and the module docstring describe each phase.
