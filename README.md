# XENO Unified-4K

The per-tile weight router: for every 4096-weight tile it chooses between
Top7-3Bit, v7-4Bit and v6-tANS using a cost model.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Why it matters

Dense BF16 weights are heterogeneous inside one tensor: some tiles favour the
fast SIMD path, some favour entropy coding. A router that picks per tile is how
mixed tensors get from ~73% to ~62-65% while keeping the fast path where it wins.

## Measured (from the Linux 8-core run)

| Distribution | Entropy router (v6) | Bandwidth-aware router |
|---|---:|---:|
| Dense N(0,0.02) | 66.88% @ 3.29 GB/s | 73.18% @ 18.95 GB/s |
| Adam v >= 0 | 66.66% @ 2.98 GB/s | 78.25% @ 13.73 GB/s |
| ReLU 50% zero | 43.23% @ 3.22 GB/s | 43.23% @ 2.97 GB/s |
| Mixed | 58.94% @ 2.76 GB/s | 64.90% @ 7.30 GB/s |

Read it as a **ratio/speed trade-off**: the bandwidth-aware router is faster but
6 to 12 points larger on dense and Adam tensors. All rows `memcmp=OK`.

## Contents

| File | What |
|---|---|
| `unified4k_selfspec.c` | the original Unified-4K router + self-speculative prototype (external reference source) |
| `reimpl/unified4k_bw_aware.c` | a reconstruction of the bandwidth-aware router (cost model only, decode-cost weights are estimates) |

## Honest status

- These are **reference sources from the Linux run**, not built or verified by
  this repo's CI. The bandwidth-aware file is a **reimplementation**, not the
  original (the original was never shared).
- The router is not wired into the XENO CLI yet (issue #12 in the main project).
- The reimplementation reproduces the dense/Adam rows closely (73.13% vs 73.18%,
  78.39% vs 78.25%) but diverges on ReLU and Mixed, because the per-mode
  decode-cost weights are a guess.

## Build

```bash
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp unified4k_selfspec.c -lm -o unified4k
gcc -O2 -ffp-contract=off reimpl/unified4k_bw_aware.c -lm -o bw_aware
```

## License

MIT.
