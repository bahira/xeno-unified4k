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

## Verified here (WSL Ubuntu, 2 cores, gcc 13.3)

`unified4k_selfspec.c` builds with the command above and runs:

```
[Dense N(0,0.02)] Ratio=66.88% | Tiles(Top7=0, v7=0, v6=2048) | Dec=0.43 GB/s | memcmp=OK
[Adam v (>=0)   ] Ratio=66.66% | Tiles(Top7=0, v7=0, v6=2048) | Dec=0.42 GB/s | memcmp=OK
[ReLU (50% zero)] Ratio=43.23% | Tiles(Top7=0, v7=0, v6=2048) | Dec=0.45 GB/s | memcmp=OK
```

The ratios match the entropy-router column exactly and `memcmp=OK`. The
throughput is much lower here (0.43 GB/s decode vs 3.29 GB/s reported); note
also that on these inputs the router picks v6 for all 2048 tiles, so Top7/v7
are never exercised by this run.

`reimpl/unified4k_bw_aware.c` also builds and runs:

```
[Dense ] entropy 66.99% | bw-aware 73.13%
[Adam v] entropy 66.87% | bw-aware 78.39%
[ReLU  ] entropy 43.45% | bw-aware 73.99%
[Mixed ] entropy 46.50% | bw-aware 72.99%
```

Dense and Adam match the reported bandwidth-aware rows (73.18%, 78.25%). ReLU
does not: the reimplementation picks Top7 for every tile and gets 73.99% where
the report says 43.23% (the same as the entropy router), and Mixed is 72.99% vs
64.90%. That is the "guessed decode-cost weights" caveat made concrete: the
reimplementation should not be read as reproducing the original router.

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
