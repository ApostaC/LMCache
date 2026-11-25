Objects 1,000,000, batch 1,000 keys, 300 calls per method, hash 32 bytes. Host: Linux-5.10.134-19.103.al8.x86_64-x86_64-with-glibc2.32, 224 CPUs, Python 3.12.16.

### Latency per call (ms), median / p90

| method | python | cpp | rust | speedup cpp | speedup rust |
|---|---|---|---|---|---|
| `reserve_write` | 9.99 / 10.20 | 0.338 / 0.363 | 0.069 / 0.075 | 30x | 144x |
| `finish_write` | 8.58 / 8.73 | 0.036 / 0.038 | 0.041 / 0.047 | 239x | 210x |
| `reserve_read` | 6.73 / 7.03 | 0.114 / 0.148 | 0.075 / 0.083 | 59x | 90x |
| `unsafe_read` | 5.10 / 5.25 | 0.037 / 0.050 | 0.021 / 0.022 | 138x | 241x |
| `finish_read` | 4.75 / 4.85 | 0.037 / 0.049 | 0.021 / 0.021 | 129x | 230x |
| `touch` | 4.54 / 4.67 | 0.107 / 0.135 | 0.071 / 0.080 | 42x | 64x |
| `evict` | 7.23 / 7.39 | 0.497 / 0.551 | 0.145 / 0.152 | 15x | 50x |

### Fill, memory and garbage collection

| | python | cpp | rust |
|---|---|---|---|
| fill (keys/s) | 34,347 | 1,839,679 | 3,322,591 |
| peak RSS after fill (MiB) | 3,157 | 303 | 303 |
| full `gc.collect()` (ms) | 1742 | 1.60 | 1.60 |
| GC-tracked objects | 14,228,611 | 14,316 | 14,292 |

### Thread scaling, total Mkeys/s

| workload | keys | impl | 1 thr | 2 thr | 4 thr | 8 thr | 16 thr |
|---|---|---|---|---|---|---|---|
| read | disjoint | python | 0.177 | 0.170 | 0.170 | 0.085 | 0.172 |
| read | disjoint | cpp | 14.69 | 21.82 | 40.90 | 69.29 | 109 |
| read | disjoint | rust | 26.47 | 35.78 | 56.13 | 84.66 | 124 |
| read | overlapping | python | 0.192 | 0.180 | 0.077 | 0.179 | 0.180 |
| read | overlapping | cpp | 15.51 | 27.22 | 47.19 | 74.40 | 121 |
| read | overlapping | rust | 30.65 | 40.26 | 60.92 | 91.07 | 137 |
| write | disjoint | python | 0.060 | 0.110 | 0.117 | 0.056 | 0.113 |
| write | disjoint | cpp | 3.05 | 3.78 | 3.74 | 3.64 | 3.63 |
| write | disjoint | rust | 11.57 | 12.74 | 12.10 | 13.59 | 14.69 |
| write | overlapping | python | 0.118 | 0.066 | 0.167 | 0.187 | 0.081 |
| write | overlapping | cpp | 3.11 | 4.41 | 7.69 | 13.88 | 25.80 |
| write | overlapping | rust | 9.24 | 15.83 | 27.56 | 49.83 | 72.28 |
