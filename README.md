# pauli-hamiltonian

Before a quantum system can be diagonalized, its Hamiltonian must be turned into a matrix. For a sum of Pauli strings, that construction can dominate the work. Each Pauli string is a product of single-spin operations; applied to a computational basis state, it flips bits and contributes an exact sign or phase.

This header-only C++ library builds sparse COO and CSR Hamiltonians directly from those terms. Vectorized bit operations replace row-by-row assembly. The CUDA path emits matrix entries and assembles CSR on the device. The output can feed an exact-diagonalization solver for Hubbard and related lattice models.

## Full-build measurements

The end-to-end comparison includes CPU vectorization and sorting, GPU compaction and emission, on-device assembly, transfers, and CSR download. It does not compare only the most favorable kernel.

Median CPU-versus-GPU wall-clock speedups on an RTX 5060 Laptop, across 64 to 1,024 Pauli strings:

| Ensemble | `n=8` | `n=10` | `n=12` | `n=14` |
|---|--:|--:|--:|--:|
| Random strings | 2.0x to 10.4x | 2.5x to 17.5x | 3.0x to 7.1x | 5.1x to 8.9x |
| Diagonal-heavy | 0.9x to 6.4x | 1.9x to 9.9x | 2.5x to 7.1x | 3.0x to 6.0x |

Here `n` is the Pauli-string length, so the Hamiltonian has dimension `2^n`. GPU emission alone reaches up to `145.9x` over CPU emission, but that is not the end-to-end claim.

Below `n=12`, transfer and allocation costs usually dominate. One diagonal-heavy `n=8` case is a wash at `0.94x` with overlapping spreads. Wide repetition spreads remain at the largest sizes; [the full record](docs/RUNGS.md) includes every table and the raw-data locations.

## Exactness and physics checks

Pauli operations permute basis entries and apply exactly representable signs. That makes bitwise comparison meaningful for the dyadic test cases.

- A 306-case suite checks naive, vectorized, and GPU construction. All compared paths are bitwise identical.
- CPU vectorized emission is `1.9x` to `15.9x` faster than naive emission.
- Hubbard matrices built from Pauli strings match direct fermionic construction entrywise at `0.0` for dyadic parameters and `8.9e-16` for `t=1.1`, `U=1.3`, `L=4`.
- The worst checked spectrum difference is `6.6e-14`, against `1e-12 * ||H||_F`.

The implementation is FP64 and dependency-free. Eigen appears only in the physics tests. Current assembly limits are `n<=30` and at most 2,048 entries per row; exceeding either limit raises an error.

## Build and test

Requires CMake, a C++20 compiler, a CUDA toolchain, and Eigen3 for the tests.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/bench_build
./build/bench_gpu_build
```

The benchmarks write JSON files under `data/`. The main interfaces are `include/ph/pauli.hpp` and `include/ph/pauli_gpu.cuh`.

[docs/RUNGS.md](docs/RUNGS.md) documents the Pauli mapping, GPU assembly, all 306 checks, timing methodology, and measured limits.
