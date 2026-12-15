# Boundary-corrected curl recovery for tetrahedral Maxwell elements

[中文说明](README.zh-CN.md)

How much does boundary correction improve a recovered curl when reflection pairing is unavailable? This repository reproduces the nonhomogeneous quadratic test in **Example 2** of *Superconvergent curl recovery and adaptive refinement for tetrahedral edge elements in time-harmonic Maxwell problems* by Shuangfeng Luo, Yuying Wang and Wei Yang.

For each mesh and Nédélec family, the code solves the same three-dimensional problem once and applies three versions of polynomial-preserving recovery (PPR) to that solution. The fully corrected version requires one additional solve with the same constrained matrix.

![Weighted midpoint errors for the three recovery stages on six uniform meshes](reference/convergence.svg)

The plot uses the archived data in [reference/errors.csv](reference/errors.csv). From L6 to L7, the corrected errors converge at orders **1.9871** and **1.9868** for the first and second families, respectively.

## Quick start on Linux

Use a C++17 compiler, CMake 3.16 or later, a build tool such as Make, and Python 3.8 or later. OpenMP is optional. The reproduction script uses the Python standard library. The mesh and linear solver are included.

From the repository root, run

```bash
python3 reproduce.py
```

This builds a Release executable and runs L2–L4 for both families with two OpenMP threads. Each `PASS` checks all three recovery stages on all free edges and on the paired and one-sided subsets against the archived values. Results are written to `results/run/`. The expected L4 errors over all free-edge midpoints are

| Family | Original PPR | Paired PPR | Fully corrected PPR |
| --- | ---: | ---: | ---: |
| 1 | 1.23191e-3 | 1.00237e-3 | 1.07680e-5 |
| 2 | 1.61474e-3 | 1.28150e-3 | 8.47346e-5 |

To inspect all six archived levels without running the solver, use

```bash
python3 reproduce.py --reference-only
```

This writes the tables and figure to `results/archive/`. The `source` column and figure label distinguish archived data from new computations.

## What the test measures

On the unit cube, the field, its curl and the forcing at wavenumber $k=1$ are

$$
E=(-yz,-xz,2xy)^T/3,\qquad
\nabla\times E=(x,-y,0)^T,\qquad
f=\nabla\times\nabla\times E-E=-E.
$$

The code prescribes the tangential moments of $E$ on physical boundary edges. Each coordinate interval is divided into $n=2^\ell$ segments. Splitting each cube into six Kuhn tetrahedra gives $6n^3$ elements and $h=1/n$. The quadratic field makes the contribution of the finite element error easy to see, since PPR reproduces its affine curl from the Nédélec interpolant.

1. **Original.** Fit a quadratic vector field to oriented edge data in a patch of $3\times3\times3$ cubes. Evaluate its curl at the target edge midpoint.
2. **Paired.** When the reflected patch fits inside the domain, average the two curls at the same midpoint. A one-sided edge retains its original value.
3. **Corrected.** Estimate the derivative of the numerical curl by a local quadratic $L^2$ projection and remove its trace. Use these estimates to solve for a boundary compensation field, add the field to the numerical solution, and repeat the paired recovery. Subtract the remaining first-order term only on one-sided edges.

Both families use all their degrees of freedom in the Maxwell solve. For family 2, projection away from discrete gradients eliminates the first-moment rows in the curl fit. The correction uses only the finite element solution and mesh data.

## Reading the outputs

For comparison with the manuscript, use `convergence.svg` for Figure 2, the L6 rows in `edge_rms.csv` for Table 2 and `convergence.csv` for Supplementary Table S3. The reference CSV contains weighted errors from the original finite element runs. The script derives all orders and RMS values from these errors and the edge counts.

For a set $S$ of free edges, let $d_e$ be the error vector at the midpoint of edge $e$. The reported measures are

$$
R(S)=\left(h^3\sum_{e\in S}|d_e|^2\right)^{1/2},
\qquad
\mathrm{RMS}(S)=\frac{R(S)}{\sqrt{h^3 |S|}}.
$$

The code evaluates midpoint errors. Physical boundary edges supply boundary data and are excluded from the error sums.

| File | Contents |
| --- | --- |
| `convergence.csv` | Weighted errors on all free edges, consecutive-level orders $\log_2(R_{\ell-1}/R_\ell)$ and the corrected error as a percentage of the original. A blank order means the previous level was omitted. |
| `edge_rms.csv` | Root-mean-square error per edge on the paired and one-sided subsets, and the ratio of paired to corrected RMS errors. |
| `convergence.svg` | Log–log plot of the three errors against $n$. |
| `F1_L4.csv`, etc. | One file per new solve, with group sizes, weighted errors, iteration counts, relative residuals and projection cube width in mesh cells. |

On L6 there are 164,450 one-sided edges. The paired-to-corrected RMS ratios on this subset are **529.8** and **81.8** for families 1 and 2. These ratios include both parts of the full correction.

## Running other levels

For a single case or the complete refinement study, respectively, run

```bash
python3 reproduce.py --families 2 --levels 4 --output results/f2-l4
python3 reproduce.py --levels 2 3 4 5 6 7 --threads 2 --output results/full
```

**Plan memory before running the full study.** L7 has 12,582,912 tetrahedra. The family-2 assembler reserves space for up to 144 coordinate entries per tetrahedron. At 24 bytes per entry this reservation alone is about 40.5 GiB. Additional memory is needed for sparse matrices, mesh data and vectors. Use `--reference-only` to explore the fine-level results on a small machine.

Both systems use Jacobi-scaled MINRES with relative tolerance $10^{-11}$ and absolute tolerance $10^{-14}$. The primary solve also checks the original free equations and prescribed moments. The regression test requires exact edge counts and relative agreement of each weighted error within $10^{-4}$ to allow for floating-point variation. A failed solve or comparison returns a nonzero exit status.

## Source and tests

- [src/quadratic.cpp](src/quadratic.cpp) defines the data, solves the Maxwell problem and accumulates errors.
- [patch_recovery.hpp](include/analysis/patch_recovery.hpp) defines the patches, reflection pairs and one-sided response.
- [curl_derivative.hpp](include/analysis/curl_derivative.hpp) evaluates the projected derivative using volume integrals.
- [postprocessor.hpp](include/analysis/postprocessor.hpp) assembles the compensation data and applies both corrections.
- [reproduce.py](reproduce.py) checks the results and produces the tables.

To build manually and run the two-family L2 regression test, use

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
(cd build && ctest --output-on-failure)
OMP_NUM_THREADS=2 ./build/quadratic 4 1 > F1_L4.csv
```

The executable takes `LEVEL FAMILY` and writes CSV to standard output. Progress goes to standard error. For a C++-only build, add `-DBUILD_TESTING=OFF` when configuring CMake.
