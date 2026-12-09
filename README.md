# pauli-hamiltonian

Vectorized construction of a sparse (COO/CSR) Hamiltonian from a sum of
Pauli strings: bit manipulation, parity tracking, and index scatter
instead of row-by-row assembly. Every factor is a sign flip or a
component swap, so the fast path is exact in FP64, which is what makes
the bitwise gates below meaningful. The physics payload is Hamiltonian
construction for Hubbard and t-J quantum simulation, the canonical
cuprate models; the output feeds exact diagonalization directly.

## Vendor gap

There is no matrix to multiply, so there is nothing for cuBLAS or
cuSPARSE to do. The operation is parity of bitmasks and index
scattering: the most library-resistant kernel in this portfolio.

## Status

- CTest 3/3: CPU bitwise gate, GPU bitwise gate, Hubbard physics
  validation. 306 gate cases; naive, vectorized, and both GPU builds
  bitwise-identical.
- All measured tables are from a governor-pinned idle-machine rerun,
  bitwise gates passed per case before timing.

## Headline: full build, GPU path vs CPU

CPU `emit_vectorized + assemble` vs the full GPU path (compaction,
upload, emit, on-device assembly, CSR download), median-of-9 wall clock
ratio; ranges span string counts 64-1024:

| ensemble | n=8 | n=10 | n=12 | n=14 |
|---|---|---|---|---|
| random | 2.0-10.4x | 2.5-17.5x | 3.0-7.1x | 5.1-8.9x |
| diag-heavy | 0.9-6.4x | 1.9-9.9x | 2.5-7.1x | 3.0-6.0x |

The GPU assembly removes the CPU stable-sort bottleneck and is
bitwise-identical to the CPU assemble on every timed case.

## Key numbers

- GPU emit kernel vs CPU emit: up to ~146x (142.8-145.9x at n = 14
  random), with tight spreads; the work is a perfectly parallel
  fixed-slot scatter.
- CPU vectorized vs naive, generation kernel alone: 1.9-15.9x.
- Hubbard validation: Pauli-built vs direct fermionic matrices agree
  entrywise at 0.0 (dyadic t, U) and 8.9e-16 (t = 1.1, U = 1.3, L = 4);
  spectra agree at 6.6e-14 worst case against a 1e-12*||H||_F
  tolerance; the U = 0 chain matches analytic tight-binding subset sums
  at 3.9e-14.

## Honest limits

- End-to-end GPU emit loses below n = 12: transfer and allocation
  dominate, and the crossover only lands around n = 12-14, with several
  cells near or below 1x.
- One wash cell in the full build: diag-heavy n = 8 with 64 strings at
  0.94x, overlapping spreads; at 256×256 the whole build is
  sub-millisecond on both sides.
- Wide rep spreads persist at the largest sizes even pinned (GPU
  allocation variance); medians reported, raw reps in the JSON.
- Assembly bounds: at most 2048 entries per row and n <= 30; both
  throw loudly past the limit.

## Build and test

```bash
cmake -B build && cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_build          # writes data/pauli_build_bench.json
./build/bench_gpu_build      # writes data/pauli_gpu_build_bench.json
```

## Repository layout

- `include/ph/pauli.hpp`: the whole library (header-only,
  dependency-free): string types, naive and vectorized builders, shared
  stable-sort CSR assembly, bitwise equality and Hermiticity checks.
- `include/ph/pauli_gpu.cuh`: GPU triplet emission with no atomics and
  the on-device assembly (`assemble_device`, `build_gpu_full`).
- `tests/`: the shared 306-case gate suite, CPU and GPU bitwise gates,
  Hubbard validation (Eigen linked there only, as an oracle).
- `benchmarks/`: CPU timing sweep and GPU vs CPU build comparison, both
  writing JSON with raw per-rep timings and machine metadata.

## Future directions / restart

- **Activation:** owner review must identify a concrete Hamiltonian-builder
  consumer or explicitly scope a new artifact; no implementation queue is
  active.
- **Next action:** decide whether to reuse the builders and physics oracles,
  preserving the measured size-dependent GPU limits.
- **First gate:** CTest 3/3 with the 306-case bitwise and Hubbard physics
  checks, then reproduction of the selected baseline before timing claims.

## Deeper reading

- `docs/RUNGS.md`: the full record: the Pauli-string mapping, the GPU
  assembly design, every gate, all three measured tables, caveats.
