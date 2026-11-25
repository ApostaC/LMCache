# SPDX-License-Identifier: Apache-2.0
"""Benchmark the L1 index implementations.

Usage::

    # Every importable implementation, one subprocess each, then the report.
    python bench/bench_l1_index.py all --out-dir bench/results

    # One implementation into <out-dir>/<impl>.json.
    python bench/bench_l1_index.py run --impl python --out-dir bench/results

    # Rebuild the Markdown comparison from existing results.
    python bench/bench_l1_index.py report bench/results

Phases of ``run`` (defaults in brackets):

1. Fill: write ``--objects`` [1,000,000] resident keys, ``--batch`` [1,000]
   keys per ``reserve_write`` + ``finish_write``.
2. Latency: ``--calls`` [300] rounds; each round times, in order,
   ``reserve_write`` and ``finish_write`` of a new batch, ``reserve_read``,
   ``unsafe_read`` and ``finish_read`` of a random resident batch, ``touch``
   of another, and ``evict(batch)``, so the index stays at ``--objects``.
   Reports median, p90 and mean per method. The garbage collector stays on,
   as in production.
3. GC: duration of a full ``gc.collect()`` with the index populated (median
   of 3) and the number of objects the collector tracks.
4. Thread scaling, for ``--threads`` [1,2,4,8,16] caller threads, each run
   for ``--scaling-seconds`` [2.0]:

   - ``read``: ``reserve_read`` + ``unsafe_read`` + ``finish_read`` of a
     random batch. ``disjoint``: each thread reads its own slice of the
     resident keys. ``overlapping``: all threads read the same 16 batches.
   - ``write``: ``reserve_write`` + ``finish_write`` of new keys, then
     ``evict`` as many keys as were admitted. ``disjoint``: each thread
     writes its own keys. ``overlapping``: all threads write the same keys
     in the same order, so they race for every key.

   Reports total keys per second over all threads (keys handed to batch
   calls, ``evict`` counted by keys removed) and calls per second.

Each implementation runs in its own process so heap size and GC state do not
leak between them.
"""

# Standard
from pathlib import Path
import argparse
import gc
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Third Party
import implementations  # noqa: E402

PREFIX = b"model=meta-llama/Llama-3.1-8B-Instruct;salt=;group=0;tags="
LATENCY_METHODS = (
    "reserve_write",
    "finish_write",
    "reserve_read",
    "unsafe_read",
    "finish_read",
    "touch",
    "evict",
)
# kv_rank values for keys written after the fill; the fill uses rank 0.
WRITE_RANK_BASE = 1 << 20
OVERLAP_BATCHES = 16


def _percentile(sorted_values: list[float], q: float) -> float:
    """Nearest-rank percentile of an ascending list."""
    rank = max(0, min(len(sorted_values) - 1, round(q * len(sorted_values)) - 1))
    return sorted_values[rank]


def _summary_ms(samples_s: list[float]) -> dict[str, float]:
    ordered = sorted(samples_s)
    return {
        "median_ms": statistics.median(ordered) * 1e3,
        "p90_ms": _percentile(ordered, 0.9) * 1e3,
        "mean_ms": statistics.fmean(ordered) * 1e3,
    }


def _rss_mb() -> float:
    """Peak resident set size of this process in MiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


class Workload:
    """Key material and helpers shared by every phase."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.n = args.objects
        self.batch = args.batch
        self.hash_len = args.hash_len
        rng = random.Random(args.seed)
        # Fill keys are rank 0 and hash i of this buffer; later writes reuse
        # the first batches of hashes under fresh kv_ranks.
        self.hashes = rng.randbytes(self.n * self.hash_len)
        self.write_handles = b"".join(
            (i + 1).to_bytes(8, sys.byteorder) for i in range(self.batch)
        )
        self.zeros = bytes(self.batch)

    def fill_batch(self, start: int) -> bytes:
        """Hashes of fill keys ``start .. start + batch - 1``."""
        hl = self.hash_len
        return self.hashes[start * hl : (start + self.batch) * hl]

    def fill_handles(self, start: int) -> bytes:
        return b"".join(
            (start + i + 1).to_bytes(8, sys.byteorder) for i in range(self.batch)
        )

    def write_hashes(self, slot: int) -> bytes:
        """One of the first batches of hashes, reused under new kv_ranks."""
        return self.fill_batch((slot % max(1, self.n // self.batch)) * self.batch)


def _fill(index, pid: int, w: Workload) -> float:
    start_t = time.perf_counter()
    for start in range(0, w.n - w.batch + 1, w.batch):
        h = w.fill_batch(start)
        status = index.reserve_write(pid, 0, h, w.fill_handles(start))
        assert status == w.zeros, "fill: reserve_write failed"
        assert index.finish_write(pid, 0, h) == w.zeros, "fill: finish_write failed"
    return time.perf_counter() - start_t


def _latency(index, pid: int, w: Workload, calls: int, seed: int) -> dict:
    """Time each batch method; see the module docstring, phase 2."""
    # Evict removes the least recently used fill keys first; reads and
    # touches stay in the upper half, which survives ``calls * batch``
    # evictions as long as that is below n / 2.
    if calls * w.batch > w.n // 2:
        raise SystemExit(
            f"--calls * --batch ({calls * w.batch}) must be <= --objects / 2 "
            f"({w.n // 2}) so reads only hit resident keys"
        )
    rng = random.Random(seed)
    lo, hi = w.n // 2, w.n - w.batch
    samples: dict[str, list[float]] = {m: [] for m in LATENCY_METHODS}
    clock = time.perf_counter
    for i in range(calls):
        new_h = w.write_hashes(i)
        rank = WRITE_RANK_BASE + i
        read_h = w.fill_batch(rng.randrange(lo, hi))
        touch_h = w.fill_batch(rng.randrange(lo, hi))

        t0 = clock()
        s_rw = index.reserve_write(pid, rank, new_h, w.write_handles)
        t1 = clock()
        s_fw = index.finish_write(pid, rank, new_h)
        t2 = clock()
        s_rr, _ = index.reserve_read(pid, 0, read_h)
        t3 = clock()
        s_ur, _ = index.unsafe_read(pid, 0, read_h)
        t4 = clock()
        s_fr = index.finish_read(pid, 0, read_h)
        t5 = clock()
        index.touch(pid, 0, touch_h)
        t6 = clock()
        evicted = index.evict(w.batch)
        t7 = clock()

        assert s_rw == s_fw == s_rr == s_ur == s_fr == w.zeros, "latency: miss"
        assert len(evicted) == 8 * w.batch, "latency: short eviction"
        for method, dt in zip(
            LATENCY_METHODS,
            (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6),
            strict=True,
        ):
            samples[method].append(dt)
    return {m: _summary_ms(s) for m, s in samples.items()}


def _gc(repeats: int = 3) -> dict:
    durations = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        gc.collect()
        durations.append(time.perf_counter() - t0)
    return {
        "collect_ms_median": statistics.median(durations) * 1e3,
        "collect_ms_all": [d * 1e3 for d in durations],
        "tracked_objects": len(gc.get_objects()),
    }


def _scaling_run(
    index,
    pid: int,
    w: Workload,
    workload: str,
    key_set: str,
    threads: int,
    seconds: float,
    rank_base: int,
) -> tuple[dict, int]:
    """Run one scaling point; returns the result and the kv_ranks used."""
    barrier = threading.Barrier(threads + 1)
    stop = threading.Event()
    keys_done = [0] * threads
    calls_done = [0] * threads
    ranks_used = [0] * threads
    errors: list[BaseException] = []
    lo, hi = w.n // 2, w.n - w.batch
    slice_len = (hi - lo) // threads

    def reader(t: int) -> None:
        rng = random.Random(t)
        if key_set == "disjoint":
            base, span = lo + t * slice_len, max(1, slice_len - w.batch)
            starts = None
        else:
            base, span = lo, 1
            starts = [lo + j * w.batch for j in range(OVERLAP_BATCHES)]
        barrier.wait()
        keys = calls = 0
        while not stop.is_set():
            if starts is None:
                h = w.fill_batch(base + rng.randrange(span))
            else:
                h = w.fill_batch(starts[rng.randrange(OVERLAP_BATCHES)])
            index.reserve_read(pid, 0, h)
            index.unsafe_read(pid, 0, h)
            index.finish_read(pid, 0, h)
            keys += 3 * w.batch
            calls += 3
        keys_done[t], calls_done[t] = keys, calls

    def writer(t: int) -> None:
        barrier.wait()
        keys = calls = j = 0
        while not stop.is_set():
            if key_set == "disjoint":
                rank, h = rank_base + j * threads + t, w.write_hashes(j * threads + t)
            else:
                rank, h = rank_base + j, w.write_hashes(j)
            index.reserve_write(pid, rank, h, w.write_handles)
            admitted = index.finish_write(pid, rank, h).count(0)
            removed = len(index.evict(admitted)) // 8 if admitted else 0
            keys += 2 * w.batch + removed
            calls += 3 if admitted else 2
            j += 1
        keys_done[t], calls_done[t] = keys, calls
        ranks_used[t] = j * threads if key_set == "disjoint" else j

    body = reader if workload == "read" else writer

    def guarded(t: int) -> None:
        try:
            body(t)
        except BaseException as exc:  # re-raised in the main thread
            errors.append(exc)
            stop.set()

    pool = [threading.Thread(target=guarded, args=(t,)) for t in range(threads)]
    for thread in pool:
        thread.start()
    barrier.wait()
    t0 = time.perf_counter()
    time.sleep(seconds)
    stop.set()
    for thread in pool:
        thread.join()
    elapsed = time.perf_counter() - t0
    if errors:
        raise errors[0]
    result = {
        "workload": workload,
        "key_set": key_set,
        "threads": threads,
        "seconds": elapsed,
        "keys_per_s": sum(keys_done) / elapsed,
        "calls_per_s": sum(calls_done) / elapsed,
    }
    return result, max(ranks_used) + threads


def _scaling(index, pid: int, w: Workload, args: argparse.Namespace) -> list[dict]:
    results = []
    # Reads first: the write runs evict the fill keys the reads use.
    rank_base = WRITE_RANK_BASE + args.calls
    for workload in ("read", "write"):
        for key_set in ("disjoint", "overlapping"):
            for threads in args.threads:
                result, ranks = _scaling_run(
                    index,
                    pid,
                    w,
                    workload,
                    key_set,
                    threads,
                    args.scaling_seconds,
                    rank_base,
                )
                rank_base += ranks
                results.append(result)
                print(
                    f"  scaling {workload:5s} {key_set:11s} x{threads:<2d} "
                    f"{result['keys_per_s'] / 1e6:8.2f} Mkeys/s",
                    flush=True,
                )
    return results


def run(args: argparse.Namespace) -> Path:
    """Benchmark one implementation and write ``<out-dir>/<impl>.json``."""
    impl = implementations.load(args.impl)
    w = Workload(args)
    # The baseline's pool must hold the index plus one batch in flight per
    # scaling thread (overlapping writers each stage before evicting).
    capacity = w.n + w.batch * (max(args.threads) + 2)
    index = impl.create(args.hash_len, capacity)
    pid = index.intern_prefix(PREFIX)

    print(f"[{impl.name}] fill {w.n} objects", flush=True)
    fill_s = _fill(index, pid, w)
    assert index.resident_count() == w.n
    rss_after_fill = _rss_mb()
    print(f"[{impl.name}] fill {fill_s:.2f}s, latency x{args.calls}", flush=True)
    latency = _latency(index, pid, w, args.calls, args.seed)
    print(f"[{impl.name}] gc", flush=True)
    gc_result = _gc()
    print(f"[{impl.name}] scaling", flush=True)
    scaling = _scaling(index, pid, w, args) if args.threads else []
    implementations.close(index)

    result = {
        "impl": impl.name,
        "params": {
            "objects": w.n,
            "batch": w.batch,
            "calls": args.calls,
            "hash_len": args.hash_len,
            "threads": args.threads,
            "scaling_seconds": args.scaling_seconds,
            "seed": args.seed,
        },
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
        },
        "fill": {"seconds": fill_s, "keys_per_s": w.n / fill_s},
        "latency": latency,
        "gc": gc_result,
        "rss_mb_after_fill": rss_after_fill,
        "scaling": scaling,
    }
    out = Path(args.out_dir) / f"{impl.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[{impl.name}] wrote {out}", flush=True)
    return out


def _fmt(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _speedup(ratio: float) -> str:
    return f"{ratio:.0f}x" if ratio >= 10 else f"{ratio:.1f}x"


def report(out_dir: Path) -> str:
    """Build ``summary.md`` from every ``<impl>.json`` in ``out_dir``."""
    results = []
    for name in implementations.ALL_NAMES:
        path = out_dir / f"{name}.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
    if not results:
        raise SystemExit(f"no results in {out_dir}")
    names = [r["impl"] for r in results]
    base = results[0] if results[0]["impl"] == "python" else None
    lines = []
    p = results[0]["params"]
    lines.append(
        f"Objects {p['objects']:,}, batch {p['batch']:,} keys, "
        f"{p['calls']} calls per method, hash {p['hash_len']} bytes. "
        f"Host: {results[0]['env']['platform']}, "
        f"{results[0]['env']['cpu_count']} CPUs, "
        f"Python {results[0]['env']['python']}."
    )
    lines.append("")
    lines.append("### Latency per call (ms), median / p90")
    lines.append("")
    header = "| method | " + " | ".join(names) + " |"
    if base and len(results) > 1:
        header += " " + " | ".join(f"speedup {n}" for n in names[1:]) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (header.count("|") - 1))
    for method in LATENCY_METHODS:
        cells = [
            f"{_fmt(r['latency'][method]['median_ms'])} / "
            f"{_fmt(r['latency'][method]['p90_ms'])}"
            for r in results
        ]
        if base and len(results) > 1:
            b = base["latency"][method]["median_ms"]
            cells += [
                _speedup(b / r["latency"][method]["median_ms"]) for r in results[1:]
            ]
        lines.append(f"| `{method}` | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### Fill, memory and garbage collection")
    lines.append("")
    lines.append("| | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    rows = [
        ("fill (keys/s)", lambda r: f"{r['fill']['keys_per_s']:,.0f}"),
        ("peak RSS after fill (MiB)", lambda r: f"{r['rss_mb_after_fill']:,.0f}"),
        ("full `gc.collect()` (ms)", lambda r: _fmt(r["gc"]["collect_ms_median"])),
        ("GC-tracked objects", lambda r: f"{r['gc']['tracked_objects']:,}"),
    ]
    for label, cell in rows:
        lines.append(f"| {label} | " + " | ".join(cell(r) for r in results) + " |")
    lines.append("")
    if any(r["scaling"] for r in results):
        lines.append("### Thread scaling, total Mkeys/s")
        lines.append("")
        threads = results[0]["params"]["threads"]
        lines.append(
            "| workload | keys | impl | "
            + " | ".join(f"{t} thr" for t in threads)
            + " |"
        )
        lines.append("|---|---|---|" + "---|" * len(threads))
        for workload in ("read", "write"):
            for key_set in ("disjoint", "overlapping"):
                for r in results:
                    by_t = {
                        s["threads"]: s["keys_per_s"]
                        for s in r["scaling"]
                        if s["workload"] == workload and s["key_set"] == key_set
                    }
                    cells = [_fmt(by_t[t] / 1e6) if t in by_t else "-" for t in threads]
                    lines.append(
                        f"| {workload} | {key_set} | {r['impl']} | "
                        + " | ".join(cells)
                        + " |"
                    )
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "summary.md").write_text(text)
    return text


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--objects", type=int, default=1_000_000)
    parser.add_argument("--batch", type=int, default=1000)
    parser.add_argument("--calls", type=int, default=300)
    parser.add_argument("--hash-len", type=int, default=32)
    parser.add_argument(
        "--threads",
        type=lambda s: [int(x) for x in s.split(",") if x],
        default=[1, 2, 4, 8, 16],
        help="comma-separated thread counts; empty skips scaling",
    )
    parser.add_argument("--scaling-seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="benchmark one implementation")
    p_run.add_argument("--impl", choices=implementations.ALL_NAMES, required=True)
    _add_run_args(p_run)
    p_all = sub.add_parser("all", help="every importable implementation + report")
    _add_run_args(p_all)
    p_rep = sub.add_parser("report", help="rebuild summary.md")
    p_rep.add_argument("out_dir")
    args = parser.parse_args()

    if args.cmd == "run":
        run(args)
    elif args.cmd == "report":
        print(report(Path(args.out_dir)))
    else:
        found, missing = implementations.available()
        for name, err in missing.items():
            print(f"skip {name}: {err}", flush=True)
        forwarded = sys.argv[2:]
        for impl in found:
            subprocess.run(
                [sys.executable, __file__, "run", "--impl", impl.name, *forwarded],
                check=True,
            )
        print(report(Path(args.out_dir)))


if __name__ == "__main__":
    main()
