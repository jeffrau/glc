# Optional NLCE graph cross-check

This test regenerates the graphs and subtraction weights with
[Lincege.jl](https://github.com/rightleftspin/Lincege.jl) 1.0.0.
It runs only on request. Ordinary builds, pytest and CTest need no Julia.

From the repository root, use a Python environment with GLC installed
and Julia 1.11 or newer on PATH.

```sh
python -B tests/lincege/check.py
python -B tests/lincege/check.py --extended
```

Choose either command. The extended check includes every order of the
quick check and applies the same comparisons at the higher orders.

To test a source build instead, configure CMake with `BUILD_TESTING=ON`
and `GLC_BUILD_PYTHON=ON`, then run

```sh
cmake --build build --target check_lincege
cmake --build build --target check_lincege_extended
```

The first run instantiates the Julia project in this directory. It needs
access to the Julia registry and packages unless already available locally.
The manifest is ignored by Git. With the manifest and packages in place,
set `JULIA_PKG_OFFLINE=true` to run offline. Graph exports go to a temporary
directory. Missing dependencies or incomplete output fail the test.

## Coverage

| Lattice | Growth unit | Quick | Extended |
| --- | --- | ---: | ---: |
| Square | Site | 8 | 10 |
| Square with different horizontal and vertical exchanges | Site | 5 | 8 |
| Triangular | Site | 6 | 8 |
| Honeycomb | Site | 6 | 10 |
| Kagome | Site | 6 | 9 |
| Simple cubic | Site | 5 | 7 |
| Square | Bond | 6 | 8 |
| Kagome | Triangle | 6 | 8 |

The numbers are maximum orders. The extended check includes 1,967 graph
classes across the eight cases, up from 243. Its largest open graph has
17 spins. Julia traverses each lattice depth first on one worker to avoid
holding a large number of suspended tasks in memory.

Julia defines periodic bonds explicitly. GLC discovers nearest neighbours
from positions for the uniform lattices. In the two grouped expansions
only selected units contribute bonds. Their isolated spins occupy column
one in Lincege and order zero in GLC. For kagome triangles the Julia input
uses integer coordinates along the primitive directions, so shared corners
have identical translation labels. The six-triangle loop has twelve sites,
one fewer than a six-triangle tree.

1. For each order, compare translations per cell, the distribution of site
   counts, isomorphism classes and subcluster counts before and after
   combining repeats. Disable spatial reduction for this census. Multiply
   Lincege's per-site coefficients by the cell size and require integers
   within `1e-8` before rounding out floating-point noise.
2. Rebuild each Julia graph as an isolated GLC model. Check the number
   of embedded and distinct connected subclusters at every lower order
   separately for each parent.
3. Solve each open graph as one cell using GLC. Combine its extensive
   energy with Lincege's signed weights and compare each per-spin increment
   with GLC's ordinary lattice run, including its default reductions.
   The spin-½ Ising model has field 0.37 and exchange 1, with vertical
   exchange −0.63 in the two-colour case. A nonzero field distinguishes
   trees that agree at zero field. Large positive and negative terms
   cancel at high orders. To avoid extra rounding, the reference sum treats
   the returned binary64 energies as exact fractions until the final
   division by cell size. Compare at β = 0.45, 1.7 and 3.0 with absolute
   and relative tolerances of `1e-11`.

The finite-cluster energy solver is shared. This checks graph generation,
grouping and linked subtraction. It cannot detect a solver error common
to both paths or establish equality of every adjacency matrix from counts.
