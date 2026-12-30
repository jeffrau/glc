# Numerical linked-cluster expansions

[Python guide](../python-interface.md) · [Runnable example](../../examples/python/nlce.py) · [Observables](observables.md)

Use `glc.nlce` to compute equilibrium properties of a quantum model at
specified temperatures or in its [ground state](#zero-temperature).
At positive temperatures one full diagonalization of each distinct open
cluster supplies the entire grid. Each order adds clusters of a given size.
The [expansion scheme](#choose-what-grows) specifies how to count that size.

The result contains numerical increments and partial sums. For Taylor
coefficients in inverse temperature, use [the same magnet with `glc.high_temperature`](getting-started.md#a-square-antiferromagnet-at-high-temperature).

| Task | Start here |
|---|---|
| Choose the clusters and check their size | [What order counts](#choose-what-grows) and [how to inspect a plan](#inspect-the-calculation) |
| Measure a response | [Static susceptibility and covariance](#measurements) or [equilibrium time correlations](#equilibrium-time-correlations) |
| Use a long grid | [Kubo susceptibility across temperatures](#summing-static-responses-across-temperatures) or [time samples at one temperature](#summing-a-time-grid) |
| Control cost | [Memory limits](#limits-and-solver-options), [dense precision](#dense-diagonalization-precision) and [ground-state solvers](#optional-xdiag-solver) |
| Assess convergence | [Transform a saved sequence](#transform-a-saved-sequence) and [compare successive orders](#interpreting-a-result) |

```text
glc.nlce(model, *, order, temperatures=None, betas=None, expansion=None, symmetry=None, limits=None, backend=None, solver='auto', ground_state=False, arithmetic=None, dense_solver='auto')
```

The same cluster schemes support [quenches, diagonal ensembles and spatial entanglement](nlce-states.md).
Use `glc.quench_nlce` or `glc.diagonal_ensemble_nlce` with a prepared product state.
For a spatial cut, use `glc.renyi_entropy` with a ground-state calculation
or [`glc.log_negativity`](nlce-states.md#thermal-logarithmic-negativity)
with a thermal calculation.

## A first calculation

Take the spin-half square-lattice Heisenberg antiferromagnet with $J=1$.

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), 1)

c = glc.nlce(m, temperatures=[1, 2, 4], order=6)
c.add_observable("z", glc.spin("z"))
r = c.run()
print(r.plan)

print(r.orders)
print(r.energy.at_order(6))
print(r.susceptibility("z").at_order(6))
print(r.heat_capacity().increments[-1])
```

At $T/J=2$ the six-site sum gives $E/J=-0.2016066000$ per spin.
Each row is one order. Columns follow the supplied temperature list,
including duplicates. For each quantity, `values` gives the bare partial sums,
`at_order(n)` selects one row by its order label, and `increments` gives
the individual contributions. A first row labelled zero is a physical baseline.

Use either `temperatures=` with $T>0$ in energy units ($k_B=1$), or `betas=`
with $\beta\geq 0$. A scalar gives one column. The point `betas=0` gives
the infinite-temperature trace, including the entropy. Results expose both
`r.betas` and `r.temperatures`.

## Sweep a conserved charge

Use `calc.set_charge_sweep(name, shifts)` for a family of Hamiltonians
$H(x)=H-xQ$. Register $Q$ as an observable first. For a chemical
potential, $Q$ is the total number and $x=\mu-\mu_0$ if the model
already contains $-\mu_0 Q$. For a field in energy units, $Q$ can be
the sum of the spin projections along the field.

```python
import glc

chain = glc.model()
site = chain.add_spin(.5)
chain.add_exchange(site, site, [1], 1.)
calc = glc.nlce(chain, order=5, temperatures=[.5, 1.])
calc.add_observable("Z", glc.spin("z"))
calc.set_charge_sweep("Z", [-.25, 0., .25])
sweep_plan = calc.plan(threads=1)
sweep = calc.run(threads=1)
for x, T, moment, chi in zip(
    sweep.charge_shifts, sweep.temperatures,
    sweep.expectation("Z").at_order(5), sweep.susceptibility("Z").at_order(5)
):
    print(x, T, moment, chi)
```

The grid contains every input temperature for the first shift, then every
temperature for the second, and so on. Order and duplicates are preserved.
Here there are six columns. The result has `charge_name == "Z"` and one
`charge_shifts` entry per column. The plan records the method
`conserved_labels`, source, number of shifts and number of inverse temperatures
per shift. In JSON, `expansion.charge_sweep` contains `source` and a nonempty
array of finite real `shifts`. The stored `betas` array gives the common
temperature axis. Python repeats that axis to align it with the columns.

Each cluster is diagonalized at the base field only. The solver keeps all
charge sectors, including the individual charges of symmetry-related copies.
It groups levels with the same joint charges and computes the conditional
partition sum, mean energy and variance once per temperature. Each group
uses its own minimum energy so a group that would underflow at the base
field can still dominate at another field. The solver shifts the group
energies, normalizes over the entire cluster, and then performs linked
subtraction independently in each column. The energy and heat capacity
are those of $H(x)$ at fixed $x$. The susceptibility of $Q$ is
$\beta(\langle Q^2\rangle-\langle Q\rangle^2)$, with the requested normalization.

The sweep is optional. It supports thermal ED for spins and matrix sites
in both arithmetic modes. All uniform observables must be real diagonal
charges in the product basis. The solver checks exact conservation on
every allowed local transition on each open cluster. This includes
additive on-site sums and, for diagonal Hamiltonians, diagonal bond sums.
A symmetry of the full lattice alone is insufficient. Planning and solving
reject uncertified probes, disabled sector splitting, a forced measurement
basis or batch width, spatial or time correlations, cuts and initial states.
For more general operators, run each shifted Hamiltonian separately.

The trace workspace grows with the spectrum and number of measured
charges. The linked rows still grow with the product of the grid lengths.
Inspect the plan before requesting a large grid. Nonlinear resummation
and differentiating in $x$ need not commute.

## Dense diagonalization precision

Set `arithmetic="double"` on `glc.nlce` to use binary64 for the dense
Hamiltonian, diagonalization and projected Gibbs matrix products.
This works with real and complex Hamiltonians, local models and spins.
The default (`None` or `"floating"`) uses C++ `long double`, which has
extra precision on some platforms. Both modes use `long double` for the
symmetry projections, thermal sums, linked subtraction and diagonal
product energies that bypass dense ED. The optional CUDA path uses
binary64 for dense probe basis changes. XDiag iterations have their own
fixed precision.

Double precision is useful when a few large symmetry blocks dominate the
cost. For example, to compare both modes on the same inputs, run
`glc.run(c.request(), arithmetic="double")` and compare each increment
against `r`. Cancellations between clusters can magnify small eigenvalue
errors. Check the last few orders, particularly at low temperatures or
near degeneracies. Use the same arithmetic in planning and execution.
A retained component basis, operator images and graph data keep their
original sizes, so total memory need not fall by a factor of two.

The result records the requested mode in `arithmetic` and the dense
precision in `precision_bits`. With `"double"` it also reports
`accumulation_precision_bits`. In native requests use
`expansion.arithmetic`. C++ callers set `NLCERequest::double_precision`.

### Optional oneMKL eigensolvers

A double-precision thermal calculation can use oneMKL for both real
symmetric and complex Hermitian blocks. This includes the eigenvectors
needed for general expectations, equal-time correlations, static Kubo
response and equilibrium time traces. An energy-only calculation or a
conserved probe may need only eigenvalues.

```python
spectrum = glc.nlce(m, order=4, betas=[0, .5], arithmetic="double",
                    dense_solver="auto")
spectrum.add_observable("z", glc.spin("z"))
result = spectrum.run(threads=1)
print(glc.has_nlce_mkl)
print(result.plan.orders[-1]["mkl_blocks"])
```

| `dense_solver` | Choice for a thermal dense block |
|---|---|
| `"auto"` | In CUDA builds try eligible blocks from dimension 1,536 for spectra alone or 1,024 with eigenvectors. Otherwise use the CPU policy. |
| `"cuda"` | Require CUDA for double thermal ED. |
| `"cpu"` | Use oneMKL when available for double thermal blocks of dimension 1,024 or larger that fit the workspace reservation. Use Eigen otherwise. |
| `"eigen"` | Use Eigen at all block sizes. |
| `"mkl"` | Require oneMKL even for small dense blocks. Reject unsupported requests at planning time. |

The threshold applies to each block after projection. Small clusters such
as those in the example produce an empty `mkl_blocks` list in automatic
mode. Each completed order lists the oneMKL subset of `dense_blocks` by
dimension and count. Diagonal energies computed directly need neither
solver. The plan also includes `dense_solver_request`, `mkl_available`
and `mkl_auto_dimension`. Native inputs use `expansion.dense_solver`.
C++ callers use `NLCERequest::dense_solver` and `NLCEDenseSolver`.

For orders that used oneMKL, `mkl_routines` reports counts by routine.
`dsyev_2stage_N` and `zheevd_N` give eigenvalues alone.
`dsyevd_V` and `zheevd_V` return the complete orthonormal basis as well.
The solver consumes the vectors in the same basis as the Hamiltonian,
including when processing one sector at a time. Eigenvectors in a
degenerate subspace can differ between solvers. Compare complete thermal
traces or subspace projectors.

Ground states, initial-state calculations and extended precision keep
their existing algorithms in automatic mode. The `solver` argument still
controls ground-state iteration. A failed oneMKL eigensolve raises an error.
The solver queries the work arrays before allocation and checks their
combined size, including the integer workspace, against the dense
reservation. Forcing oneMKL adds 64 KiB to the reservation for small-block
scratch on each non-diagonal job.

The portable build uses Eigen. Enable the optional path with
`-DGLC_WITH_MKL=ON` and the oneMKL CMake package on `CMAKE_PREFIX_PATH`
or set `MKL_DIR` to the directory containing `MKLConfig.cmake`. The
installation needs the sequential component libraries and the 64-bit
LAPACKE work interfaces for DSYEV_2STAGE, DSYEVD and ZHEEVD. Keep the shared libraries
available at runtime. Each solve runs on the calling thread, leaving
`threads` for concurrent clusters. GLC does not change the process-wide
thread settings.

When building locally, configure CMake with `-DGLC_NATIVE_ARCH=ON` to use
the build CPU's vector instructions in Eigen. This option affects the
whole build so that Eigen's memory alignment agrees across translation
units. Keep it off for portable wheels or binaries intended for other
processors. No additional numerical library is required.

### Optional CUDA eigensolvers and measurements

For a Linux build with the CUDA toolkit (12 or later), configure CMake
with `-DGLC_WITH_CUDA=ON`. Set `-DCUDAToolkit_ROOT=/opt/cuda` if needed.
A regular C++ compiler suffices. The portable build defaults to OFF.
The enabled build loads the matching CUDA runtime, cuSOLVER and cuBLAS
shared libraries on demand through the system library search path.
It can still run CPU calculations without those libraries or a GPU.

```python
print(glc.has_nlce_cuda)          # compiled support
print(glc.nlce_cuda_available())  # libraries and a visible device

device_calc = glc.nlce(m, order=4, betas=[0, .5], arithmetic="double",
                       dense_solver="auto",
                       limits={"max_device_workspace_bytes": 4 << 30,
                               "nlce_plan_sectors": True})
device_calc.add_static_structure_factor({"x": glc.spin("x"), "y": glc.spin("y")})
device_result = device_calc.run(threads=1)
for row in device_result.plan.orders:
    print(row["cuda_blocks"], row.get("cuda_routines", {}),
          row.get("cuda_fallbacks", {}))
```

In automatic mode, a missing device, a memory refusal or a failed device
operation sends that solve or product to the CPU. Use `dense_solver="cpu"`
to run the CPU policy directly. Use `"cuda"` to require the GPU for every
eligible dense solve and product, even on tiny blocks. This explicit
selection raises an error on unsupported calculations or failed device
operations. Diagonal Hamiltonians and conserved labels can bypass these
operations entirely. Use the counters to verify what ran.

A positive `limits["nlce_cuda_min_dimension"]` overrides both automatic
thresholds. The plan reports `cuda_min_dimension` for spectra alone and
`cuda_vector_min_dimension` for eigenvectors and transitions. Each
threshold applies to the dimension of the actual matrix. A cluster can
have many small projected blocks even when the full space is large. Set the threshold higher if
transfers or contention dominate. On systems with several devices, set
`CUDA_VISIBLE_DEVICES` before starting Python to select one. GLC serializes
device work within the process. CPU workers can continue on other graphs.

* `cuda_blocks` gives the subset of `dense_blocks` solved by cuSOLVER.
  Counts in `cuda_routines` distinguish real and complex spectra
  (`dsyevd_N`, `zheevd_N`) and solves returning eigenvectors
  (`dsyevd_V`, `zheevd_V`).
* `cuda_routines["verified_reorders"]` counts blocks where cuSOLVER returned nearly
  degenerate eigenvalues out of order. GLC sorts the eigenvalues and
  corresponding eigenvector columns together on the host and device.
  The largest change at any sorted position must be at most 10⁻¹²
  times the largest absolute eigenvalue. GLC then checks every column
  of H V − V diag(E) relative to that scale and V† V − I in absolute
  units. Both column norms must be at most 10⁻¹¹. An unordered spectrum
  without vectors or a failed check triggers the usual CPU retry in
  automatic mode and an error in forced CUDA mode. Already ordered
  results skip these extra products.
* For projected Gibbs measurements, the eigenvectors stay on the
  device across temperatures. `dgemm_density` and `zgemm_density` form
  one Gibbs matrix per block and temperature. GLC measures the probes
  in product coordinates on the CPU. The separate streamed vector
  algorithm still uses CPU contractions.
* `zgemm_transitions` counts binary64 changes of basis for Kubo and
  equilibrium time correlations. Each batch includes the full set of
  destination states, including transitions between sectors. The
  Boltzmann factors, response kernels, sums and linked subtraction
  stay on the CPU. Compare the final observables across backends
  when cancellations are strong.

`max_device_workspace_bytes` (8 GiB by default) bounds explicit device
arrays separately from `max_local_workspace_bytes`. The host reservation
still has to fit a CPU calculation. For projected blocks inspected by
`plan()`, GLC can query cuSOLVER's workspace without allocating the
matrices. Geometry alone cannot give exact block sizes. For other paths
GLC checks the size when the matrix dimensions become known.
`cuda_workspace_bytes` gives the largest queried requirement, including
any rejected attempt. It excludes driver and library overhead. GLC also
checks current free memory before allocation and leaves at least 256 MiB
or one sixteenth of total device memory free, whichever is larger.
A plan cannot reserve the GPU against another process.

## Zero temperature

Use `ground_state=True` alone to request the ground state of the physical
open Hamiltonian on **every** cluster. This is useful in strong fields
and for systems with a large onsite splitting. There is no reference state
or expansion parameter. Each row has a single column at $T=0$.
The saved request has an explicit
`ground_state` flag and no temperature grid.

```python
chain = glc.model(field=[0, 0, 3])
s = chain.add_spin(.5)
chain.add_exchange(s, s, [1], 1.)
gs = glc.nlce(chain, order=5, ground_state=True)
gs.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
gs.add_covariances()
gs.add_susceptibility("x")
zero = gs.run()
print(zero.energy.at_order(5), zero.expectation("z").at_order(5))
print(zero.susceptibility("x").at_order(5))
print(zero.plan.orders[-1]["min_cluster_gap"])
```

Here the fully polarized energy per spin is $-5/4$ and the transverse
susceptibility is $1/6$. Use `add_expectation` without a susceptibility
when you need only means and equal-time measurements. The solver then
retains one vector across blocks and applies each operator directly to it.
Dense ED needs only eigenvalues for energy alone. Static response may require the full basis
because, for Hermitian operators and a source $-hB$, it uses

$$
\chi_{AB}=2\,\mathrm{Re}\sum_{j>0}
\frac{\langle0|A|j\rangle\langle j|B|0\rangle}{E_j-E_0}.
$$

Thermodynamic entropy, heat capacity and log partition are unavailable on this route.
The solver stops at a degenerate or numerically unresolved lowest level,
even on an isolated site. Use a sufficiently low positive temperature if
you want the thermal mixture. That is a different physical prescription.
The minimum gap among *new solves* at a given order is a diagnostic for
cluster degeneracy. It is neither a linked weight nor a bulk excitation gap.
A resolved cluster ground state does not guarantee a common bulk phase.
The workspace estimate can exploit component splitting whenever the
calculation can discard eigenvectors between blocks.

### Optional XDiag solver

For energy, expectation values and equal-time correlations, the only state
needed for measurement is the ground state. To enable matrix-free iteration,
configure GLC with `-DGLC_WITH_XDIAG=ON` and an installed
[XDiag 0.6.0](https://github.com/awietek/xdiag/tree/v0.6.0) CMake package
on `CMAKE_PREFIX_PATH`. Build XDiag with position-independent code for
the Python module. The dependency is optional and disabled by default.
Check availability with `glc.has_xdiag` or `glc::has_xdiag()`.

```python
iter_gs = glc.nlce(chain, order=11, ground_state=True, solver="auto")
iter_gs.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
iter_gs.add_covariances()
print(iter_gs.plan().orders[-1]["xdiag_candidates"])
iterated = iter_gs.run(threads=1)
print(iterated["solver"], iterated.energy.at_order(11))
print(iterated.plan.orders[-1])
```

| `solver` | Selection |
|---|---|
| `"auto"` (default) | With XDiag, try iteration for eligible ground-state sectors of dimension at least 128, or down to 20 under memory pressure. Otherwise use dense ED. |
| `"ed"` | Use the complete finite spectrum. This is the reference for cross-checks. |
| `"xdiag"` | Require an enabled build and a supported ground-state request. Iterate sectors of dimension at least 20. Raise on iteration failure. |

All three choices use direct diagonal energies when possible and dense ED
for small blocks. A thermal grid or any static susceptibility requires
the complete spectrum. Requesting `"xdiag"` for either is an error.
Use `add_expectation` for means alone. By default `add_observable` also
requests susceptibility. In native JSON the option is `expansion.solver`.
In C++ set `NLCERequest::solver` to `NLCESolver::automatic`, `ed` or `xdiag`.

GLC searches all symmetry sectors, preserving the multiplicity of equivalent
copies. In large sectors [XDiag's block method](https://awietek.github.io/xdiag/user_guide/07-diagonalization/)
estimates two low levels together. GLC checks both vectors against the full
finite Hamiltonian in the product basis. A failed check or nonconvergence
allows a second independent start. Automatic selection can then fall back
to dense ED for sectors up to 256 if the reserved workspace permits.
An unresolved ground-state gap stops the calculation. A small residual
checks the eigenpair but cannot prove that an iterative search found the
lowest state. Cross-check with `solver="ed"` at overlapping orders,
especially near level crossings.

The iteration uses a 53-bit significand. GLC uses its ordinary floating
precision for the independent residuals, measurements and subtraction.
The full product-space dimension still sets the size of state maps and
measurement vectors. When using multiple cluster workers, keep BLAS threads
at one to avoid oversubscription.

A plan counts finite Hamiltonians eligible **before** splitting in
`xdiag_candidates`. Executed results report `ground_xdiag` when at least
one block used a verified iterative solution and `ground_ed` otherwise.
Each order gives `xdiag_solves` (finite Hamiltonians), `xdiag_blocks`
(block dimensions and counts), `dense_blocks`, `xdiag_restarts` (fresh
starts in GLC) and `dense_retries`. For successful iterations,
`max_iterations` counts the longest accepted start and
`max_relative_residual` reports the largest residual divided by the sum
of the local induced matrix 1-norms. XDiag can print intermediate warnings
even on a recovered solve. The CLI sends these to stderr.

## Choose what grows

```text
glc.sites()
glc.bonds()
glc.cells()
glc.rectangles(*, ordering='area')
```

The default is `glc.sites()`.

A new calculation takes a snapshot of the model. Choose the expansion
independently of the solver or the measurements.

```python
for expansion in [glc.sites(), glc.bonds(), glc.cells(), glc.rectangles()]:
    calc = glc.nlce(m, order=4, temperatures=2, expansion=expansion)
    print(calc.describe(), calc.run().energy.values)
```

| Scheme | Finite Hamiltonian | Order |
|---|---|---|
| `sites()` (default) | Connected set of model sites with every internal interaction | Sites, beginning at 1 |
| `bonds()` | Selected connected physical links, with onsite terms on their endpoints | Links, beginning at 0 |
| `cells()` | Connected translation cells, including all their internal interactions | Cells, beginning at 1 |
| `rectangles()` | Open boxes of whole translation cells, with every internal interaction | Volume in cells, beginning at 1 |
| `units(...)`, `tiles(...)`, `simplices(...)` | Connected sets of interaction groups sharing sites | Groups, beginning at 0 |

A model site can be a single spin, a disjoint composite block or a general
matrix space. A link comprises all interactions on one unordered pair of
model sites, with the appropriate periodic images. Opposite orientations
of the same link never count twice. Further neighbours participate in
connectivity. For example, along a chain with first and second neighbours,
sites 0 and 2 can form a two-site cluster without site 1. A two-bond arc
of a triangle excludes the third bond. Every included onsite term enters
once, even at a shared vertex. Declared zero couplings and the supports of
bond observables also count when defining the graph.

Box side lengths $L_i$ follow the primitive translations. The default
`ordering="area"` uses $\prod_i L_i$. Use `ordering="extent"` for
$\max_i L_i$ or `ordering="arithmetic"` for $\sum_i (L_i-1)$. Arithmetic
order zero includes the single cell. The algorithm keeps distinct box
orientations and counts each placement of each smaller box. Check the
maximum Hilbert space before using extent order in two or three dimensions.

## Triangles, tetrahedra and custom groups

```text
glc.simplices(k, *, bonds, remaining='error')
glc.tiles(seed, *, bonds, remaining='error')
glc.unit(*, links)
glc.units(templates, *, remaining='error')
```

In a kagome model the elementary triangles share vertices. Each nearest
neighbour link has exactly one owner. This lets us choose a triangle as
the object added at each order. It does not require treating overlapping
triangles as independent quantum sites.

```python
cell = glc.unit_cell([1, 0], [.5, .75**.5], coordinates="fractional")
a, b, d = [cell.add_site(p) for p in ([0, 0], [.5, 0], [0, .5])]
kagome = glc.model(cell, spin=.5)
nn = glc.neighbours(cell)
kagome.add_exchange(nn, 1)
triangles = glc.simplices(3, bonds=nn)
calc = glc.nlce(kagome, expansion=triangles, order=4, betas=[0, .5, 1])
plan = calc.plan()
print(plan.units, plan.unit_incidence)
print(calc.run().entropy().values)

seed = glc.tiles([a, b, d], bonds=nn)
explicit = glc.units([[a, b, d], [a, b.at([-1, 0]), d.at([0, -1])]])
for scheme in [seed, explicit]:
    check = glc.nlce(kagome, expansion=scheme, order=4, betas=1).plan()
    assert check.units == plan.units
```

`simplices(k, bonds=...)` finds complete graphs on $k$ vertices. Use
$k=4$ for the nearest-neighbour tetrahedra of pyrochlore. `tiles(seed, bonds=...)`
finds each occurrence of the seed's induced link pattern, including other
orientations. Both search in the infinite lattice, so paths must close
with the right cell shifts. Discovery fails if a selected link has zero
or multiple owners. Supply explicit groups if many patterns are possible
or discovery exceeds one million candidate steps.

For `units(...)` a list of sites selects every declared link inside that
template. To select particular links, use `glc.unit(links=...)` instead.
Each pair consists of two site handles or images. For example, a square
lattice can be covered by a translated right angle with two owned links.

```python
s = m.cell.sites[0]
corner = glc.unit(links=[(s, s.at([1, 0])), (s, s.at([0, 1]))])
corners = glc.nlce(m, expansion=glc.units([corner]), order=2, temperatures=1)
print(corners.plan())
```

Every group must be connected. A bond must belong to exactly one
translated group. For example, selecting every square plaquette would
assign each link twice. A checkerboard covering needs a larger translation
cell. If you add more interactions to a triangle model, specify
`glc.simplices(3, bonds=nn, remaining="bonds")` to count each uncovered
link as one additional group. Uncovered links ordinarily raise an error.
Only selected groups contribute links, even when a cluster already contains
the vertices of an unselected group.

## Measurements

`r.energy`, `r.log_partition()`, `r.entropy()` and `r.heat_capacity()`
are per physical spin. Use `r.energy_per_cell` and `per="cell"` on the
methods for extensive quantities per translation cell. The latter is
required when a general matrix site has no declared physical spin count.
All subtractions use extensive finite-cluster values before normalization.

- `add_observable` requests a mean and all mutual static susceptibilities
  among the observables added this way.
- `add_expectation` requests just the mean. Use `add_susceptibility(a, b)`
  to select pairs by name. Omitting the second name gives the diagonal.
- `add_covariances()` reuses the named sources as equal-time probes.
  Use `add_static_structure_factor(probes)` to choose different probes,
  including named non-Hermitian local operators.
- Means and static sources require Hermitian components. The sign convention
  for response to $B$ is $H-hB$. The thermal derivative of $\langle A\rangle$
  includes matrix elements between distinct symmetry sectors. A transverse
  susceptibility generally differs from $\beta$ times its variance.

```python
calc = glc.nlce(m, order=4, betas=[0, .5, 1])
calc.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
calc.add_susceptibility("z")
calc.add_covariances(momenta=[[0, 0], [.5, .5]])
response = calc.run()
print(response.expectation("z").values)
print(response.susceptibility("z").values)
print(response.covariance("x", "z", momentum=[.17, .29]).values)
print(response.variance("z", momentum=[.5, .5]).values)
print(response.connected_correlation("z", "z", [1, 0]).values)
```

The ordered connected tensor uses $\langle A^\dagger B\rangle-
\langle A^\dagger\rangle\langle B\rangle$. The native result retains
every real-space component pair. Requested `momenta` and `pairs` are
validated and saved with the input. Evaluate any momentum afterwards.
The phase for the ordered pair $(a,b)$ at cell displacement $R$ is
$\exp[2\pi i q\cdot(R+r_b-r_a)]$. Component positions include constituent
offsets and bond centres. `connected_correlation(a, b, delta)` accepts either two
names or individual component indices from `response["components"]`.
Names sum the corresponding components at the given cell displacement
without applying Fourier phases. The default displacement is the home cell.
Use `per="cell"` for the cell sum or the default `per="site"` for the
sum divided by the number of physical spins.

Use `connected_correlation` across both thermal APIs. For compatibility,
the older NLCE `correlation(a, b, delta)` still gives the connected pair.
Ordinary GLC's `correlation` includes the product of means by default.
NLCE saves only the connected pairs.

`variance` checks the imaginary part of each diagonal increment and returns
real values. As in ordinary GLC, a non-real diagonal beyond roundoff raises
`ValueError`. Use `covariance` to inspect complex values.

### Summing static responses across temperatures

The uniform $z$ spin in the square magnet above is conserved. To see
why GLC sometimes has to sum transitions, take [one spin in a field](response.md#one-spin-in-a-field)
with $H=-2S^z$ and measure its **transverse** response. The operator
$S^x$ connects the two levels. A single site gives the exact answer
$\chi_{xx}=\tanh(\beta)/4$ at every temperature.

```python
spin = glc.model(field=[0, 0, 2])
spin.add_spin(.5)
betas = [i/8 for i in range(9)]
transverse = glc.nlce(spin, order=1, betas=betas)
transverse.add_observable("x", glc.spin("x"))
kubo = transverse.run(threads=1)
print(kubo.susceptibility("x").at_order(1)[-1])  # 0.19039854 at beta = 1
print(kubo.plan.orders[0]["kubo_regrouped_sums"])
```

For a long temperature grid, GLC can sum the transition coefficients
once per energy level. With $p_i=e^{-\beta E_i}/Z$, a transition in the
Kubo integral carries the factor

$$
\frac{p_i-p_j}{E_j-E_i}.
$$

For well-separated levels, GLC adds opposite coefficients to levels
$i$ and $j$ and applies their probabilities afterwards. For small
$\beta |E_j-E_i|$ it evaluates the difference directly with `expm1`.
At exact degeneracy the factor is $\beta p_i$. This avoids subtracting
nearly equal probabilities. Up to twelve groups of similar positive
inverse temperatures share coefficients. Hotter points can still use
the direct expression for a transition that is safe to regroup at lower
temperature. The input order and repeated temperatures are preserved.

Pass `limits={"nlce_kubo_sum": "direct"}` to `glc.nlce` for a reference
calculation. The default `"auto"` considers regrouping from eight
temperatures onwards. `"regrouped"` requests it even on shorter grids
and retains the same small-gap safeguards. A conserved source can use
the existing scalar response path at any setting. The option applies to
thermal susceptibilities outside a conserved-charge sweep.

## Equilibrium time correlations

Use `calc.add_time_correlations(probes, times=..., pairs=...)` for ordered
connected correlations at **zero momentum**. Supply one temperature or
one inverse temperature, including `betas=[0]` at infinite temperature.
This measurement uses the equilibrium density matrix of the same
Hamiltonian that generates the time evolution. For a prepared state use
[a quench](nlce-states.md#quench-from-a-product-state).

For example, on a spin-half Heisenberg chain with exchange one, define the
oriented current $J=\sum_i (S_i^x S_{i+1}^y-S_i^y S_{i+1}^x)$. Its
infinite-temperature variance is $1/8$ per link. A single site carries
no current. A two-site cluster supplies the first contribution.

```python
import glc

chain = glc.model()
site = chain.add_spin(.5)
link = chain.add_exchange(site, site, [1], 1.)
current = glc.bond_operator(link.bond, [[0, 1, 0], [-1, 0, 0], [0, 0, 0]])
probes = {"current": current, "x": glc.spin("x")}
times = [0, .25, .5, 1., 2.]
trace = glc.nlce(chain, order=6, betas=[0])
trace.add_time_correlations(probes, times=times,
                            pairs=[("current", "current"), ("x", "current")])
trace.add_static_structure_factor({"current": current})
equilibrium = trace.run()
jj = equilibrium.time_correlation("current")
print(jj.times, jj.at_order(6))
print(equilibrium.time_correlation("x", "current").at_order(6))
print(equilibrium.variance("current").at_order(6))
```

Each named probe sums its local or bond insertions on the open cluster.
Use the same operators as for `add_static_structure_factor`, including
non-Hermitian named local operators. Omitting `pairs` requests the
autocorrelation of each probe. Otherwise GLC evaluates only the listed
ordered pairs. The first operator is adjointed. Request both directions
explicitly if you need them at the same time.

With $\hbar=1$ and $p_n=e^{-\beta E_n}/Z$, each finite cluster contributes

$$
C_{AB}(t)=\langle A^\dagger(t) B(0)\rangle_\beta
-\langle A\rangle_\beta^*\langle B\rangle_\beta
=\sum_{nm} p_n A_{mn}^* B_{mn} e^{-i(E_m-E_n)t}
-\langle A\rangle_\beta^*\langle B\rangle_\beta .
$$

The solver keeps transitions between symmetry sectors and within
degenerate eigenspaces. It subtracts the product of the two thermal means
**on each finite cluster** before subtracting embedded child weights.
The result can include genuine time-independent fluctuations. This ordered
product is generally complex, even for an autocorrelation. It satisfies
$C_{AB}(t)^*=C_{BA}(-t)$. The real part and the magnitude can differ.

- `equilibrium.time_correlation(first, second=None, per="site")` returns
  a complex curve with `orders`, `times`, `increments`, `values`, `.real`
  and `.imag`. Use `per="cell"` for a cell sum. A matrix model without a
  physical spin count requires this option.
- Times are in inverse energy units. Negative times, duplicates and input
  order are preserved. Other equilibrium quantities keep their temperature
  axis. `equilibrium.time_pairs` lists the requested pairs.
- At $t=0$ the result equals the ordered covariance at zero momentum.
  To request static susceptibility separately, use `add_observable` or
  `add_susceptibility`. The static derivative uses the Kubo integral.
- The signed derivatives are $C_{AB}^{(k)}(0)=(-i)^k M_k^{AB}$ in the
  [frequency moment convention](frequency-moments.md). Check cluster
  order convergence separately at each time.

In general, a $D$-state trace requires the full eigenbasis, with operator
columns processed in batches. The direct phase sum costs up to $D^2$ terms per
time and ordered pair. A probe certified constant on each Hamiltonian
component makes the pair time independent. The planner can then use the
diagonal of the other probe. Use `trace.plan()` before increasing the order.
This interface provides time samples only. It performs no frequency
broadening, continuation or transport extrapolation.

### Summing a time grid

Use `limits={"nlce_time_sum": "direct"}` to evaluate every transition
phase individually. The default `"auto"` selects a method for each
finite spectrum. This changes the measurement after diagonalization.
It leaves the eigenstates, connected subtraction and expansion order intact.

- **Moments** (`"moments"`) work for arbitrary time grids. Put
  $T=\max |t|$ and split each signed frequency into
  $\omega T=2b+x$ with integer $b$ and $|x|\leq 1$. For each bin
  accumulate the complex transition weights times $x^k$, $k=0,\ldots,23$.
  The phase at $u=t/T$ is $e^{2ibu}e^{ixu}$. Only the second factor
  needs a Taylor expansion. Its absolute truncation error is at most
  $1/24!$ per unit absolute weight, before roundoff and linked subtraction.
  An all-zero time grid uses the zeroth moment alone. This replaces
  repeated sums over transitions by sums over occupied bins.
- **Recurrence** (`"recurrence"`) advances the phase on a regular grid.
  It restarts every 32 samples and corrects for rounding in the supplied
  time coordinates. Decreasing grids work too.
- **Automatic selection** keeps direct evaluation below eight samples.
  From 32 samples it first considers moments when the bins fit in the
  workspace and are few compared with $D^2$. Otherwise it tries recurrence
  on regular grids and uses direct summation when neither method fits.
  If the spectral width times $T$ exceeds 8192 it uses direct summation.

The time and Kubo sums share the measurement workspace limit. Automatic
selection can fall back when space is tight. A forced method raises an
error if its required scratch space or phase range exceeds the limit,
or if a forced recurrence cannot represent the grid.

The five samples in the spin-current example use direct summation. Inspect the
recorded plan after `run()` to see how many sums used each method.

```python
for row in equilibrium.plan.orders:
    print(row["time_direct_sums"], row["time_recurrence_sums"], row["time_moment_sums"])
```

These counters and the corresponding `kubo_regrouped_sums` and
`kubo_direct_sums` count non-scalar pairs per distinct measurement,
before symmetry reconstruction.
`kubo_regrouped_terms` counts ordered transitions regrouped at one or
more temperatures. `kubo_direct_terms` counts those kept direct throughout.
Planning alone has no spectrum and cannot predict these counts.

## Inspect the calculation

`calc.plan()` returns a `glc.NLCEPlan`. The result of `calc.run()` is a
`glc.NLCEResult`. Each type has its own `save` and `load` methods.

`describe()` is a quick summary. `plan()` enumerates the geometry, counts
embeddings and estimates workspace without building the many-body Hamiltonians.
`run()` builds a fresh plan. Both accept `threads=` and optional `progress=`.
After a run, `r.plan` reads the recorded geometry and resource statistics
directly from the result. It works after loading, without repeating planning
or diagonalization. `r.plan.orders` contains the statistics for each order.
`r.orders` gives just the order labels, including zero when present.

```python
r.save("thermal.json")
loaded = glc.NLCEResult.load("thermal.json")
assert loaded.energy == r.energy
print(loaded.plan.orders[-1])
```

To run the first calculation again, pass `c.request()` to `glc.run`.
For the [command line](migration.md#run-a-calculation-from-the-command-line),
save `glc.native_input(c.request())` as JSON. In the `expansion` object,
`kind` is `"nlce"`. Supply `scheme`, an integer `order` and one of
`betas`, `temperatures` or `"ground_state": true`.

In C++, include `glc/nlce.hpp` and pass a physical `glc::OperatorModel`
and a `glc::NLCERequest` to `glc::nlce`. For example, given a model `m`,
compute thermal increments per cell on site clusters with

```cpp
glc::NLCERequest request;
request.order = 4;
request.scheme.kind = glc::NLCEScheme::Kind::sites;
request.betas = {0, 0.5, 1};
glc::NLCEResult result = glc::nlce(m, request);
```

For zero temperature, leave `betas` empty and set `request.ground_state = true`.
Choose the solver with `glc::NLCESolver::automatic`, `ed` or `xdiag`.

For thermal time correlations set a single entry in `request.betas`.
Populate `request.time_probes` with named local probes, `request.time_pairs`
with ordered pairs of their zero-based indices, and `request.times` with
the common time grid. Each `glc::NLCEQuantity::time_correlation` channel
uses the same indices and one complex column per time. Recompile C++
callers using the extended request type. In native JSON the top-level
`time_correlations` object contains `probes`, `pairs` of names and `times`.

Each row of `plan.orders` counts just that order. `translated` counts shapes
per cell, `representatives` counts spatial orbits and `solves` counts newly
encountered finite Hamiltonians. `site_counts` gives the translated
multiplicity by number of model sites. `weights` counts distinct linked
weights evaluated and `subtractions` counts the child contributions
after combining their multiplicities. Each contribution acts on all
temperatures and requested channels. The older `children` count includes
repeated child embeddings. It counts all parent orientations when probes
are present and one parent per spatial orbit for thermodynamics alone.

`plan.units` gives the resolved
endpoint pairs as basis indices with cell offsets, and
`plan.unit_incidence` counts the groups touching each basis site.
Inspect `largest_dimension` and `workspace_bound_bytes` before increasing
the order. Actual results add the largest sector dimension, sector count,
number of solves using projections and number using conserved labels.

### Composite sites and memory

One link between blocks of dimensions $d_1$ and $d_2$ acts on
$D=d_1d_2$ states. For $D>64$ the planner retains the sum of products
of the two local matrices. This applies to exchange, expectation,
susceptibility and static correlation operators. A pair of six-spin
blocks with spin one half has $D=4096$. Storing the full complex matrix
of **each** link would cost 512 MiB at 32 bytes per entry.

Graph matching checks both endpoint orders, the exact coefficients and
the local matrices. Reordering summands does not affect the match.
Algebraically equivalent factorizations written with different factors
may be solved separately. The same conservative rule applies to symmetry
tests on individual factors. Small links use their full matrix as before.

`calc.plan()["plan"]["factored_operators"]` counts distinct ordered
product operators retained in factored form. A plan never caches their
columns. A run may cache the summed nonzero columns once per operator
across jobs. The cache uses at most the remaining cluster storage budget
and `kernel_cache_bytes`. If a table would be too large, the solver
computes each column when needed. Inspect
`result["plan"]["operator_cache_bytes"]` for the reserved column storage.
These counters are separate from the ED workspace estimates.
GLC shares the underlying matrices of named block operators across links
and probe components. Large sparse operators use compressed columns.
For example, a spin-one hexagon has 729 local states. A constituent
$S^z$ has 486 nonzero entries out of 531,441. Only exact zeros are
discarded. In the physical basis there is no change of basis to apply.

The local Hamiltonian, basis matrices, genuinely dense operators and
eigenspaces can still require substantial memory. A successful plan
establishes the cluster geometry and estimates resources. It does not
establish that the largest eigensolve is practical.

### Symmetries and memory

By default, the solver uses spglib when available and keeps spin axes
fixed. It checks the onsite and oriented bond matrices and the covering.
Without spglib the default uses translations. Set `symmetry=False` to
disable spatial reduction. Different embeddings can still share a
spectrum when their decorated graphs agree.

In fixed axes, reusing a uniform expectation or susceptibility requires
each spatial operation to preserve every named operator, including its
weights, bond orientation and matrix entries. A uniform magnetization on
a square lattice can keep the quarter turns, while measuring horizontal
bonds alone can remove those rotations.

#### Axial spin rotations

Set `symmetry={"action": "axial"}` to rotate spins with the lattice.
This option requires spglib and physical spin sites or blocks of spins.
The solver verifies the actual Hamiltonian, including fields and onsite
terms, before grouping embeddings. It also checks the expansion units.
A rotation must map cells to cells in a cell expansion and boxes to boxes
in a rectangle expansion. A field or an inequivalent coupling can shrink
the usable group. Look at `result["plan"]["spatial_operations"]` and the
`translated`, `representatives` and `solves` counts for each order.

```python
if glc.has_spglib:
    square = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, .7])
    a = square.add_spin(.5, [0, 0])
    square.add_exchange(a, a, [1, 0], [[1, 0, 0], [0, .4, 0], [0, 0, .6]])
    square.add_exchange(a, a, [0, 1], [[.4, 0, 0], [0, 1, 0], [0, 0, .6]])
    axial = glc.nlce(square, order=3, betas=[.2, 1.],
                     symmetry={"action": "axial"})
    axial.add_static_structure_factor({"u": glc.spin([.3, -.2, .7])})
    measured = axial.run()
    print(measured.variance("u", momentum=[.17, .29]).values)
```

#### Inferred spin-space rotations

Set `symmetry={"action": "spin_space"}` when the spin rotation can differ
from the spatial rotation. For each spatial operation the shared
[spin-space search](performance.md#check-the-symmetry-action) looks for one orthogonal spin
map $R$ in a common Cartesian frame. It uses the fields, exchange tensors
and onsite anisotropies. GLC verifies the complete Hamiltonian and retains
a closed set of operations compatible with the covering. The search can
miss a valid symmetry, in which case more clusters may need solving.

For example, on the square lattice below a spatial quarter turn exchanges
horizontal and vertical links. The spin rotation that exchanges their
couplings is a quarter turn about the **spin y axis**, which preserves
the field. This model has four spatial operations with fixed or axial
spin axes and eight with inferred spin rotations. The fourth order needs
five finite solves instead of nine.

```python
if glc.has_spglib:
    compass = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, .7, 0])
    a = compass.add_spin(.5, [0, 0])
    compass.add_exchange(a, a, [1, 0], [[1, 0, 0], [0, .4, 0], [0, 0, .6]])
    compass.add_exchange(a, a, [0, 1], [[.6, 0, 0], [0, .4, 0], [0, 0, 1]])
    inferred = glc.nlce(compass, order=4, betas=[.2, 1.],
                        symmetry={"action": "spin_space", "require_reduction": True})
    inferred.add_static_structure_factor({"u": glc.spin([.3, -.2, .7])})
    result = inferred.run()
    print(result["plan"]["spin_action"], result["plan"]["spatial_operations"])
    print([row["solves"] for row in result.plan.orders])
    print(result.variance("u", momentum=[.17, .29]).at_order(4))
```

#### Measurements and local axes

Both rotation modes require spglib and physical spin sites or blocks.
The operator can be any supported one-site or bond probe. It need not
share the symmetry or have partners in the request. For each placement
the solver takes the requested matrix $O$ back to the solved cluster as
$U^\dagger O U$. For products it does this on each factor in the
requested order. Expectation values, Kubo pairs, ordered covariances
and equilibrium time traces retain their original labels. The physical
positions and displacements enter linked subtraction and Fourier phases.

GLC can also share measurements. For example, the three Cartesian spin
operators on a site span all rotated spin directions on that site. Once
the solver has measured the nine entries of a pair's correlation tensor,
it can recover any two directions by contracting that tensor. It checks
linear relations on the actual local matrices of the requested probes.
This also works for higher-spin multipoles, complex operators, masks and
oriented bonds. For a factored bond the solver works in the spans of its
left and right factors.

For means and static susceptibilities the basis consists of independent
Hermitian sums. For spatial correlations the solver treats each insertion
separately. For ordered time traces it uses the requested sums and keeps
the time grid. If $A=\sum_i a_i O_i$ and $B=\sum_j b_j O_j$, their
connected ordered correlation is $\sum_{ij} a_i^* b_j C_{ij}$.
The solver reconstructs these quantities on each finite cluster before
subtracting its children. A small set of directions can cost less to
measure directly than a complete tensor.

Automatic selection compares the number of operators and pair traces
before and after sharing. In each order, `measurement_basis_solves`
counts the finite problems that used this optimization. Over those
problems `measurement_inputs` counts the operator slots across distinct
assignments and `measurement_rank` counts the slots measured. These
fields are absent when no problem used the optimization. To check a
calculation against the original measurement path use
`limits={"nlce_measurement_basis": False, "nlce_sector_streaming": False}`.

Both modes first try unitary operations. To allow antiunitary maps as
well, use e.g. `symmetry={"action": "spin_space", "antiunitary": True}`.
The plan then reports `antiunitary_operations`, counting retained spatial
maps that use an antiunitary lift. For $U K$ with complex conjugation $K$,
the operator in the solved cluster is $(U^\dagger O U)^*$. The solver
conjugates the resulting trace and reverses the time argument for
equilibrium dynamics. It preserves the requested order of the operators.
With a shared basis it obtains the negative time from
$C_{ij}(-t)=C_{ji}(t)^*$, even for a grid containing only positive times.

For local axes, include `"frames": frames` in either symmetry dictionary.
Supply one right-handed orthonormal $3\times3$ matrix per physical
spin, in site order and then constituent order inside a block. Its
columns are the local $x,y,z$ axes expressed in global Cartesian coordinates.
Omit `frames` for global axes. For a spatial operation $Q$ taking spin
$i$ to $j$, the spin map in local coordinates is $F_j^T R F_i$.
For the unitary axial action $R=\det(Q)Q$. For spin-space symmetry
the solver infers $R$ after expressing the interactions in the common
frame. The same rule applies when the operation permutes spins inside a block.

The default geometry and relative tensor tolerances are $10^{-6}$ and
$10^{-12}$. Use `geometry_tolerance` and `tensor_tolerance` in the symmetry
dictionary to change them. Resolve weak symmetry breaking with a tighter
tensor tolerance or check against `symmetry=False`. Set
`require_reduction=True` in the dictionary to require a nonidentity
operation after the covering check. The group limits `max_operations`
and `max_bytes` default to 4,096 and 256 MiB. The inventory also charges
the symmetry and transformed probes to `max_support_workspace_bytes`.
Initial states and spatial entropy cuts use translated placements.
Requesting either rotation mode for them or for raw matrix sites raises an error.

#### Linked weights

Two graphs can share a weight when they have the same order, finite
Hamiltonian, operator assignments and subtraction rule. For site and bond
expansions the graph determines the connected subclusters. For cells,
units and rectangles the solver additionally compares the list of child
weights and their multiplicities. Ordered equal-time correlations retain
explicit placements for the entire request so displacements and Fourier
phases survive. These rules apply at positive and zero temperature.

On a finite graph the solver uses connected
components of product states and a bounded search for commuting
involutions, including verified site permutations and basis reversal.
The search keeps up to six independent site permutations. When a symmetry
maps a whole component onto another one, the solver transports its
eigenvectors or charge labels as well as its energies. All states still
contribute. For a thermal trace the solver checks each measured sum and
each spatial insertion separately. If a diagonal operator Q is constant
on every connected component of the Hamiltonian in the product basis,
its value labels the eigenstates. The static response to B then equals
β times their connected covariance, even if B changes sectors. A conserved
sum need not have conserved local terms. The solver retains inter-sector
transitions for the other responses.

`label_solves` counts finite Hamiltonians for which labels suffice for all
measurements. In a thermal run `label_responses` counts susceptibility
pairs evaluated using at least one label, once per distinct measurement
on each finite Hamiltonian. This includes pairs in mixed requests that
need eigenvectors for other operators.

Each completed order reports the maximum number of generators including
reversal (`max_generators`), and how many components and states were
transported (`reused_components`, `reused_states`). `dense_blocks` lists the
dimensions and counts of matrices actually diagonalized. Direct diagonal
reads do not enter that histogram. `sectors` counts blocks solved or read.

### Thermal symmetry blocks

Thermal ED can diagonalize and measure one symmetry block at a time.
For a finite Hamiltonian the solver first finds the connected components
of product states. It then tests for sites that can be interchanged with
**all other sites fixed**. Their dimensions, onsite terms and both
orientations of every affected link must agree exactly. This test applies
to spin and general local models. For example, a triangle with identical
sites and identical symmetric exchange tensors admits all six permutations,
even for unequal x, y and z couplings.

For each such set the solver separates the rows of the permutation
representations using the commuting sums of swaps
$J_k=\sum_{i<k}(i\,k)$. It keeps every row, including rows with
degenerate energies. To bound the local change of basis, a group
uses at most 256 local product states. Larger sets can split into
subgroups. Swaps between different connected components are handled
by component transport. A further search for commuting operations
can exchange entire groups and include a verified basis reversal.
Any symmetry missed by these searches leaves a larger block.

The probes can distinguish every site. To compute an ordered equal-time
product the solver contracts $\langle A\psi|B\psi\rangle$ in the
original product basis. Both images can reach other symmetry sectors
and other connected components. For short temperature grids with
several small local operators the solver can instead form the Gibbs
matrix in one block and apply $A^\dagger B$ directly. For repeated
products on a small set of sites it can trace out the other sites once
and reuse the resulting reduced matrix. This cache fits inside the dense
workspace reservation. Both methods
retain the complete intermediate space. The solver normalizes by the
partition function of the **whole finite cluster** and subtracts the
disconnected product once, before linked subtraction.

A static susceptibility also qualifies if one operator in every
requested pair has a certified constant value on each component.
A general Kubo response or time correlation needs energy-resolved
transitions and retains the full basis. Ground states, quenches and
diagonal ensembles use their existing algorithms.

The automatic thermal path considers sector streaming at 512 product
states and above. For smaller eligible problems it also checks the projected
blocks if the unreduced dense solve would exceed the memory budget or
if many spatial insertions can share a short temperature grid.

The Gibbs path requires at most eight temperatures and small local
operators. Even an unsplit spectrum qualifies when several distinct
operator assignments share the spectrum and their number reaches the
grid size. For 16 through 1,024 product states a single assignment also
qualifies when it includes spatial insertions and has at least six
operator slots and at least three slots per temperature. This second
rule requires the product of dimension and grid size to be at most
4,096 to limit the cost of forming the Gibbs matrices. The solver
checks workspace costs including the measurement buffers. An explicit
column batch size selects the eigenvector route instead.

A uniform longitudinal probe on a Hamiltonian conserving total spin along
that axis is particularly cheap. Each eigenstate inherits its magnetization
from its component, so the trace requires only eigenvalues.

To inspect a large calculation, pass
`limits={"nlce_plan_sectors": True}` to the NLCE constructor. This
also considers small clusters. Calling `calc.plan()` then traverses
the product basis and constructs small local permutation tables.
It skips dense finite-cluster diagonalization. This inspection can
take appreciable time and memory.

`sector_dimensions` lists dimensions and counts of the dense solves
in the streamed part of each order. The completed calculation reports
all actual dense solves in `dense_blocks`. The additional counts
`sector_streams`, `permutation_solves` and `density_solves` describe
finite Hamiltonians using projected blocks, interchangeable-site
groups and block Gibbs matrices. `max_permutation_sites` is the size
of the largest group. These fields appear on orders that use the
projected path. `streamed_solves` counts streamed measurements on both
the component and projected paths. `largest_streamed_component` is
the largest parent component, which can exceed `largest_sector`.

The default width targets 4 MiB of operator columns per solve, with at
least one column. The workspace budget can reduce the width further.
For example, `limits={"nlce_batch_columns": 8}` allows up to eight input
columns. This is useful for checking memory and results. A run still
needs space for the eigensolver, any dense eigenbasis and the stored
cluster data. A budget too small for a single column or for diagonalization
stops the run.

On each completed thermal order, `batched_solves` counts finite Hamiltonians
whose measurements used more than one batch. `batch_columns` gives the
largest width used at that order. It is zero if no operator columns
were needed, including for the block Gibbs matrix calculation.

## Limits and solver options

Pass `limits` to `glc.nlce`. The default support memory budget is 8 GiB.
Omitting `max_clusters` or setting it to `None` leaves the cluster count
uncapped. Set `limits={"max_clusters": 100_000}` to stop at that count
even when more clusters would fit. An explicit count leaves the memory
checks in place. See [workspace estimates](performance.md#how-workspace-estimates-work).

The constructor arguments `solver`, `dense_solver` and `arithmetic` select
how to solve each cluster. The following keys belong inside `limits`.

| Key | Effect |
|---|---|
| `nlce_kubo_sum` | [Static response](#summing-static-responses-across-temperatures) across temperatures. Use `"auto"` (default), `"direct"` or `"regrouped"`. |
| `nlce_time_sum` | [Equilibrium time grid](#summing-a-time-grid). Use `"auto"` (default), `"direct"` or `"moments"`. A regular grid also allows `"recurrence"`. |
| `nlce_graphs=False` | Disable graph reuse for finite solves and weights. Spatial reduction remains independent. |
| `nlce_measurement_basis` | Omit for automatic sharing. Use `False` to measure each distinct assignment directly or `True` to try a common basis even when the estimated work increases. Unstable relations or insufficient support space retain direct measurements. |
| `nlce_weight_reuse=False` | Keep the original subtraction for each placement, including every spatial image for measured operators. This leaves spectral graph reuse available. |
| `sector_blocks=False` | Force one unsplit sector, including for diagonal Hamiltonians. |
| `nlce_automorphisms=False` | Keep component splitting and skip the involution search. |
| `nlce_sector_streaming` | Set `True` to select projected blocks for eligible thermal problems, or `False` for the original component and full-basis algorithms. |
| `nlce_permutations=False` | Skip interchangeable-site groups. Keep the commuting involution search. |
| `nlce_plan_sectors=True` | Inspect eligible symmetry blocks in `plan()` and report their workspace estimates. |
| `nlce_pair_sectors=False` | Solve equivalent components independently while retaining parity projections. |
| `thermal_real_arithmetic=False` | Force complex arithmetic in the eigensolver. |
| `max_clusters`, `max_support_workspace_bytes` | Optional count cap and memory budget for cluster records and optional column tables. |
| `max_device_workspace_bytes`, `nlce_cuda_min_dimension` | [CUDA memory budget and threshold](#optional-cuda-eigensolvers-and-measurements) for automatic device selection. |
| `kernel_cache_bytes` | Cap the shared factored operator column cache. The default is 64 MiB. Set zero to disable it. |
| `max_states` | Optional explicit cap on the full product dimension for a solve. |
| `nlce_max_iterations` | Positive bound per XDiag start (default 500). Requires iterative ground-state selection. |
| `nlce_batch_columns` | Positive integer upper bound on thermal measurement columns per batch. An explicit width selects operator columns in place of block Gibbs matrices. |
| `max_local_workspace_bytes` | Bound the estimated simultaneous ED and measurement workspaces across workers. |

For an unreduced control set `symmetry=False` and use
`nlce_graphs=False`, `nlce_measurement_basis=False` and `sector_blocks=False`. The default planning estimate uses
the full dimension before sector reductions so that geometry planning
can handle very large clusters. Use `nlce_plan_sectors=True` for a closer
estimate. During a solve GLC automatically counts eligible projected blocks
before applying the workspace limit. It budgets for the largest block,
projection tables, the temperature grid and measurements. If a projected
job exceeds the limit, the error includes its largest block dimension.
Workspace estimates exclude Python, allocator overhead and some temporary
data. They are not hard process memory limits.
A failing run raises an exception. It never silently lowers the order.

## Transform a saved sequence

Every observable grid supports [Euler and Wynn](extrapolation.md#euler-and-wynn-transformations)
and real Padé analysis. Each column is independent. The data come from the
saved increments, so the transformations require no new diagonalizations.

```python
curve = loaded.energy
print(curve.wynn(cycles=2).at_order(6))
print(curve.euler(start=4).values)
fit = curve.pade(3, 3)
print(fit.at_order(6), fit.diagnostics[0][0])
print(curve.wynn_table()["columns"][0]["approximants"][-1])
print(curve.euler_table()["columns"][0]["transformed_orders"])
print(curve.pade_table(max_degree=3)["columns"][0]["eligible_fits"])
```

The returned curves have `orders`, `temperatures`, `betas`, `values` and
`diagnostics`. The last two use the same row and column indices. A failed
estimate is `None`, with the reason in the corresponding diagnostic.
The table methods return one complete table per input column in `columns`.
Repeated temperatures stay in the original order. These operations also
work on the single ground-state column.

For Padé, form $\sum_n \Delta P_n z^n$ and evaluate at **$z=1$**.
This auxiliary variable counts the chosen units. A bond or unit baseline
is the constant term. A site expansion starts at power one and has zero
constant term. A $[m/n]$ curve has a single output order $m+n$.
The usual [Padé screening rules](extrapolation.md#screen-a-table-before-quoting-a-value)
apply. An intervening pole can leave a finite raw value in the diagnostics
while the displayed estimate is missing. For complex correlators use
Wynn or Euler directly, or choose `.real` and `.imag` before a real Padé fit.
Fitting those parts independently permits different poles.

### A control with a known thermodynamic limit

For the spin-half chain $H=4\sum S_i^z S_{i+1}^z-0.8\sum S_i^z$,
the largest transfer-matrix eigenvalue gives
$\log Z/L=-\beta+\log[\cosh(0.4\beta)+
\sqrt{\sinh^2(0.4\beta)+e^{4\beta}}]$.
These are ten-site results for $\log Z/L$.

| $T$ | Bare | Euler from 4 | Wynn, one cycle | Wynn, two cycles | Padé [5/5] | Exact |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1.842989 | 2.024908 | 2.024776 | 2.026241 | 2.024336 | 2.024330 |
| 1 | 1.133178 | 1.137909 | 1.137895 | 1.137892 | 1.137892 | 1.137892 |
| 2 | 0.820623 | 0.820634 | 0.820634 | 0.820634 | 0.820634 | 0.820634 |

At the lowest temperature, a second Wynn cycle moves farther from the
exact value. Extra cycles consume orders and can amplify numerical noise.

## Interpreting a result

For each cluster subtract the weights of all proper connected children
with their embedding multiplicities. For bonds and groups, isolated sites
supply order zero. Sum the resulting weights per translation cell. Each
scheme contains different terms at a given order. Compare several
successive orders within each scheme and compare different schemes when
possible.

For example, at $T/J=2$ the square Heisenberg energy per spin at site
orders 8, 9 and 10 is $-0.201569$, $-0.201563$ and $-0.201566$ in units
of $J$. At $T/J=0.5$ those sums are $-2.035$, $+1.173$ and $-2.751$.
The latter sequence is unusable as a low-temperature estimate.
Full ED controls the finite-cluster trace. It provides no guarantee that
the cluster sequence converges. There is no automatic extrapolation.

NLCE supports finite-range quantum onsite and two-site
interactions and floating-point arithmetic. Classical spin descriptors,
partial thermal spectra, frequency-dependent response,
higher derivatives, rational and quad NLCE, independent spin-space searches
and arbitrary non-Abelian symmetry groups are outside this implementation.
