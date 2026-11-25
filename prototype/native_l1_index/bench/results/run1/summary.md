Objects 1,000,000, batch 1,000 keys, 300 calls per method, hash 32 bytes. Host: Linux-5.10.134-19.103.al8.x86_64-x86_64-with-glibc2.32, 224 CPUs, Python 3.12.16.

### Latency per call (ms), median / p90

| method | python | cpp | rust | speedup cpp | speedup rust |
|---|---|---|---|---|---|
| `reserve_write` | 9.94 / 10.18 | 0.354 / 0.399 | 0.066 / 0.071 | 28x | 149x |
| `finish_write` | 8.57 / 8.73 | 0.036 / 0.039 | 0.041 / 0.047 | 238x | 208x |
| `reserve_read` | 6.74 / 7.05 | 0.119 / 0.155 | 0.070 / 0.080 | 56x | 96x |
| `unsafe_read` | 5.10 / 5.27 | 0.037 / 0.050 | 0.021 / 0.022 | 139x | 243x |
| `finish_read` | 4.70 / 4.83 | 0.037 / 0.050 | 0.021 / 0.022 | 128x | 227x |
| `touch` | 4.54 / 4.67 | 0.112 / 0.143 | 0.066 / 0.077 | 40x | 68x |
| `evict` | 7.24 / 7.37 | 0.521 / 0.593 | 0.142 / 0.149 | 14x | 51x |

### Fill, memory and garbage collection

| | python | cpp | rust |
|---|---|---|---|
| fill (keys/s) | 34,694 | 1,681,128 | 3,366,129 |
| peak RSS after fill (MiB) | 3,157 | 304 | 304 |
| full `gc.collect()` (ms) | 1763 | 1.62 | 1.57 |
| GC-tracked objects | 14,228,611 | 14,316 | 14,292 |

### Thread scaling, total Mkeys/s

| workload | keys | impl | 1 thr | 2 thr | 4 thr | 8 thr | 16 thr |
|---|---|---|---|---|---|---|---|
| read | disjoint | python | 0.175 | 0.165 | 0.169 | 0.090 | 0.173 |
| read | disjoint | cpp | 14.38 | 21.03 | 40.53 | 68.90 | 108 |
| read | disjoint | rust | 26.72 | 39.10 | 58.07 | 84.97 | 124 |
| read | overlapping | python | 0.189 | 0.178 | 0.077 | 0.181 | 0.182 |
| read | overlapping | cpp | 15.30 | 26.80 | 47.11 | 74.26 | 121 |
| read | overlapping | rust | 31.11 | 40.84 | 60.47 | 89.47 | 133 |
| write | disjoint | python | 0.059 | 0.110 | 0.118 | 0.056 | 0.114 |
| write | disjoint | cpp | 3.08 | 3.93 | 3.78 | 3.77 | 3.65 |
| write | disjoint | rust | 11.55 | 11.97 | 11.85 | 13.76 | 14.66 |
| write | overlapping | python | 0.118 | 0.064 | 0.168 | 0.189 | 0.081 |
| write | overlapping | cpp | 3.20 | 4.56 | 7.74 | 14.17 | 26.32 |
| write | overlapping | rust | 9.19 | 16.47 | 27.68 | 49.46 | 61.58 |
