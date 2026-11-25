Objects 1,000,000, batch 1,000 keys, 300 calls per method, hash 32 bytes. Host: Linux-5.10.134-19.103.al8.x86_64-x86_64-with-glibc2.32, 224 CPUs, Python 3.12.16.

### Latency per call (ms), median / p90

| method | python | cpp | rust | speedup cpp | speedup rust |
|---|---|---|---|---|---|
| `reserve_write` | 9.93 / 10.22 | 0.350 / 0.367 | 0.065 / 0.070 | 28x | 153x |
| `finish_write` | 8.45 / 8.61 | 0.036 / 0.037 | 0.041 / 0.045 | 235x | 208x |
| `reserve_read` | 6.78 / 7.11 | 0.117 / 0.151 | 0.069 / 0.078 | 58x | 98x |
| `unsafe_read` | 5.15 / 5.32 | 0.038 / 0.051 | 0.021 / 0.024 | 137x | 242x |
| `finish_read` | 4.74 / 4.86 | 0.037 / 0.050 | 0.021 / 0.023 | 129x | 223x |
| `touch` | 4.53 / 4.68 | 0.109 / 0.141 | 0.067 / 0.076 | 41x | 68x |
| `evict` | 7.27 / 7.42 | 0.519 / 0.549 | 0.142 / 0.148 | 14x | 51x |

### Fill, memory and garbage collection

| | python | cpp | rust |
|---|---|---|---|
| fill (keys/s) | 34,690 | 1,778,715 | 3,387,091 |
| peak RSS after fill (MiB) | 3,157 | 303 | 303 |
| full `gc.collect()` (ms) | 1768 | 1.61 | 1.57 |
| GC-tracked objects | 14,228,611 | 14,316 | 14,292 |

### Thread scaling, total Mkeys/s

| workload | keys | impl | 1 thr | 2 thr | 4 thr | 8 thr | 16 thr |
|---|---|---|---|---|---|---|---|
| read | disjoint | python | 0.178 | 0.168 | 0.170 | 0.087 | 0.172 |
| read | disjoint | cpp | 14.48 | 21.99 | 41.79 | 67.93 | 110 |
| read | disjoint | rust | 26.53 | 39.39 | 57.43 | 85.57 | 124 |
| read | overlapping | python | 0.194 | 0.180 | 0.079 | 0.178 | 0.180 |
| read | overlapping | cpp | 15.41 | 27.24 | 47.60 | 75.49 | 121 |
| read | overlapping | rust | 30.56 | 42.71 | 60.35 | 90.47 | 135 |
| write | disjoint | python | 0.059 | 0.111 | 0.118 | 0.056 | 0.113 |
| write | disjoint | cpp | 3.15 | 3.70 | 3.80 | 3.68 | 3.61 |
| write | disjoint | rust | 11.43 | 11.61 | 11.93 | 13.88 | 14.11 |
| write | overlapping | python | 0.118 | 0.065 | 0.168 | 0.189 | 0.081 |
| write | overlapping | cpp | 3.20 | 4.46 | 7.68 | 14.08 | 26.58 |
| write | overlapping | rust | 9.14 | 16.12 | 27.72 | 50.07 | 87.47 |
