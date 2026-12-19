# Numerical linked-cluster expansions

[Python guide](../python-interface.md) · [Runnable example](../../examples/python/nlce.py) · [Observables](observables.md)

**Experimental.** Use `glc.experimental.nlce` to calculate equilibrium properties of
a quantum model at specified temperatures. Each finite open cluster is solved
by full diagonalization. A single spectrum serves the entire temperature grid.
The order counts sites, bonds, boxes or other building blocks. Use
`glc.high_temperature` when you want Taylor coefficients in inverse temperature.

## A first calculation

Take the spin-half square-lattice Heisenberg antiferromagnet with $J=1$.

```python
import glc
from glc import experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), 1)

c = ex.nlce(m, temperatures=[1, 2, 4], order=6)
c.add_observable("z", glc.spin("z"))
print(c.plan())
r = c.run()

print(r.orders)
print(r.energy.at_order(6))
print(r.susceptibility("z").values[-1])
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
gs = ex.nlce(chain, order=5, ground_state=True)
gs.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
gs.add_covariances()
gs.add_susceptibility("x")
zero = gs.run()
print(zero.energy.at_order(5), zero.expectation("z").at_order(5))
print(zero.susceptibility("x").at_order(5))
print(zero["plan"]["orders"][-1]["min_cluster_gap"])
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

Entropy, heat capacity and log partition are unavailable on this route.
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
Check availability with `glc.has_xdiag` or `glc::experimental::has_xdiag()`.

```python
iter_gs = ex.nlce(chain, order=11, ground_state=True, solver="auto")
iter_gs.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
iter_gs.add_covariances()
print(iter_gs.plan().orders[-1]["xdiag_candidates"])
iterated = iter_gs.run(threads=1)
print(iterated["solver"], iterated.energy.at_order(11))
print(iterated["plan"]["orders"][-1])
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

A new calculation takes a snapshot of the model. Choose the expansion
independently of the solver or the measurements.

```python
for expansion in [ex.sites(), ex.bonds(), ex.cells(), ex.rectangles()]:
    calc = ex.nlce(m, order=4, temperatures=2, expansion=expansion)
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
triangles = ex.simplices(3, bonds=nn)
calc = ex.nlce(kagome, expansion=triangles, order=4, betas=[0, .5, 1])
plan = calc.plan()
print(plan.units, plan.unit_incidence)
print(calc.run().entropy().values)

seed = ex.tiles([a, b, d], bonds=nn)
explicit = ex.units([[a, b, d], [a, b.at([-1, 0]), d.at([0, -1])]])
for scheme in [seed, explicit]:
    check = ex.nlce(kagome, expansion=scheme, order=4, betas=1).plan()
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
template. To select particular links, use `ex.unit(links=...)` instead.
Each pair consists of two site handles or images. For example, a square
lattice can be covered by a translated right angle with two owned links.

```python
s = m.cell.sites[0]
corner = ex.unit(links=[(s, s.at([1, 0])), (s, s.at([0, 1]))])
corners = ex.nlce(m, expansion=ex.units([corner]), order=2, temperatures=1)
print(corners.plan())
```

Every group must be connected. A bond must belong to exactly one
translated group. For example, selecting every square plaquette would
assign each link twice. A checkerboard covering needs a larger translation
cell. If you add more interactions to a triangle model, specify
`ex.simplices(3, bonds=nn, remaining="bonds")` to count each uncovered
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
calc = ex.nlce(m, order=4, betas=[0, .5, 1])
calc.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
calc.add_susceptibility("z")
calc.add_covariances(momenta=[[0, 0], [.5, .5]])
response = calc.run()
print(response.expectation("z").values)
print(response.susceptibility("z").values)
print(response.covariance("x", "z", momentum=[.17, .29]).values)
print(response.variance("z", momentum=[.5, .5]).values)
print(response.correlation("z", "z", [1, 0]).values)
```

The ordered connected tensor uses $\langle A^\dagger B\rangle-
\langle A^\dagger\rangle\langle B\rangle$. The native result retains
every real-space component pair. Requested `momenta` and `pairs` are
validated and saved with the input. Evaluate any momentum afterwards.
The phase for the ordered pair $(a,b)$ at cell displacement $R$ is
$\exp[2\pi i q\cdot(R+r_b-r_a)]$. Component positions include constituent
offsets and bond centres. `correlation(a, b, delta)` accepts either two
names or individual component indices from `response["components"]`.
Names sum the corresponding components at the given cell displacement
without applying Fourier phases.

## Inspect the calculation

`describe()` is a quick summary. `plan()` enumerates the geometry, counts
embeddings and estimates workspace without building the many-body Hamiltonians.
`run()` builds a fresh plan. Both accept `threads=` and optional `progress=`.
A result can be saved without any original site handles.

```python
r.save("thermal.json")
loaded = ex.NLCEResult.load("thermal.json")
assert loaded.energy == r.energy
print(loaded["plan"]["orders"][-1])
```

`glc.run(calc.request())` gives the same calculation. The native JSON
request has `expansion.kind="nlce"`, a tagged `scheme`, an integer
`order` and one of `betas`, `temperatures` or `ground_state=true`. The CLI accepts this via
`glc run request.json` after serialization with `glc.native_input`.
C++ callers can pass a physical `glc::OperatorModel` and an
`NLCERequest` to `glc::experimental::nlce` from `glc/nlce.hpp`.
C++ requests use inverse temperatures or set `ground_state` with an empty
`betas` vector. They return increments per cell.

Each row of `plan.orders` counts just that order. `translated` counts shapes
per cell, `representatives` counts spatial orbits and `solves` counts newly
encountered finite Hamiltonians. `site_counts` gives the translated
multiplicity by number of model sites. `plan.units` gives the resolved
endpoint pairs as basis indices with cell offsets, and
`plan.unit_incidence` counts the groups touching each basis site.
Inspect `largest_dimension` and `workspace_bound_bytes` before increasing
the order. Actual results add the largest sector dimension, sector count,
number of solves using projections and number using conserved labels.

### Symmetries and memory

With spglib available, the solver checks spatial permutations against the
physical onsite and oriented bond matrices and the chosen covering, with
spin axes fixed. Otherwise it uses translations. Set `symmetry=False` to
disable spatial reduction. Different embeddings can share a spectrum
when the full decorated graphs agree. Measured operators retain their
site maps and phases. On a finite graph the solver uses connected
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

The thermal solver applies operators to batches of eigenvectors. All
temperatures share the same batch. Each nonconserved response still
includes every final state, including states in other symmetry sectors.
For equal-time correlations, the two orientations are complex conjugates
before spatial embedding. The result retains both orientations.

The default width targets 4 MiB of operator columns per solve, with at
least one column. The workspace budget can reduce the width further.
For example, `limits={"nlce_batch_columns": 8}` allows up to eight input
columns. This is useful for checking memory and results. A run still
needs space for the eigensolver, any dense eigenbasis and the stored
cluster data. A budget too small for a single column or for diagonalization
stops the run.

On each completed thermal order, `batched_solves` counts finite Hamiltonians
whose measurements used more than one batch. `batch_columns` gives the
largest width used at that order, or zero if no operators were measured.

Supply an ordinary `limits` dictionary to the constructor.

| Key | Effect |
|---|---|
| `nlce_graphs=False` | Disable reuse between isomorphic finite Hamiltonians. |
| `sector_blocks=False` | Force one unsplit sector, including for diagonal Hamiltonians. |
| `nlce_automorphisms=False` | Keep component splitting and skip the involution search. |
| `nlce_pair_sectors=False` | Solve equivalent components independently while retaining parity projections. |
| `thermal_real_arithmetic=False` | Force complex arithmetic in the eigensolver. |
| `max_clusters`, `max_support_workspace_bytes` | Bound enumeration and estimated storage for the cluster records. |
| `max_states` | Optional explicit cap on the full product dimension for a solve. |
| `nlce_max_iterations` | Positive bound per XDiag start (default 500). Requires iterative ground-state selection. |
| `nlce_batch_columns` | Positive integer upper bound on thermal measurement columns per batch. Omit for automatic sizing. |
| `max_local_workspace_bytes` | Bound the estimated simultaneous ED and measurement workspaces across workers. |

For an unreduced control set `symmetry=False` and both
`nlce_graphs=False` and `sector_blocks=False`. The planning estimate uses
the full dimension before sector reductions. At run time the solver can
refine an over-budget estimate using product-state components for
eigenvalue-only jobs. Workspace estimates exclude Python, allocator
overhead and some temporary data. They are not hard process memory limits.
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

The experimental solver supports finite-range quantum onsite and two-site
interactions and ordinary floating arithmetic. Classical spin descriptors,
partial thermal spectra, frequency-dependent response,
higher derivatives, rational and quad NLCE, combined spin-space rotations
and general non-Abelian sector reductions are outside this implementation.
