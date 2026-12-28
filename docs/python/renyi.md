# Rényi series

[Python guide](../python-interface.md) · [References](references.md) · [Validation](#validation)

For high-temperature series see [Thermal mutual information](#thermal-mutual-information).

## Ground-state Rényi entropy

For numerical values including the von Neumann entropy on open clusters,
use [`glc.renyi_entropy` with NLCE](nlce-states.md#ground-state-cuts).
The series interface below requires integer indices and `plan_only=False`.

**Experimental.** Compute the entanglement across a
spatial cut as an ordinary series in the perturbation parameter. For
a pure ground state, integer $n \geq 2$ and a region $A$, the quantity is

$$
S_n(A)=\frac{\log\mathrm{Tr}(\rho_A^n)}{1-n},
\qquad \rho_A=\mathrm{Tr}_{\bar A}|\psi\rangle\langle\psi|.
$$

GLC uses natural logarithms. The reference must be a stable product
of local ground states. In an ordered Ising phase the reference selects
one branch. There is no extra contribution from a superposition of
symmetry-related vacua.

## Square-lattice example

Take $H=-h\sum_i \sigma_i^x-J\sum_{\langle ij\rangle}\sigma_i^z\sigma_j^z$.
GLC uses $S=\sigma/2$, so the spin field is $2h$ and the exchange is
$-4J$. With both scales set to one, the high-field variable is $J/h$.

```python
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
m = glc.model(cell, spin=0.5, field=[2, 0, 0])
m.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

x = ([1, 0], 0.5)
y = ([0, 1], 0.5)
calc = glc.high_field(m, order=6)
r = ex.renyi_entropy(calc, planes=[x], indices=[2, 6, 10], threads=1)
line = r.series(2)
corner = ex.renyi_entropy(calc, planes=[x, y]).series(2)
print(line.coefficients)
print(corner.coefficients)
```

The line series starts with $\lambda^2/8+63\lambda^4/128$ per
boundary spacing. One right-angle corner contributes
$-7\lambda^4/64-101\lambda^6/128$.
For the ordered branch the variable changes to $h/J$.

```python
ordered = glc.ising(m, axes=[[0, 0, 1]], order=8)
low = ex.renyi_entropy(ordered, planes=[x]).series(2)
print(low.coefficients[4])
r.save("line.json")
restored = ex.RenyiResult.load("line.json")
sixth = restored.series(6)
```

## Calling conventions

```text
ex.renyi_entropy(calculation, *, planes, indices=(2,), threads=None, progress=None, plan_only=False)
r.series(index=2)
r.save(path)
ex.RenyiResult.load(path)
```

* Use an unmeasured floating-point `high_field`, `ising` or
  `local_product` calculation. Independent reference fields and
  longitudinal Ising counterterms follow their usual conventions.
  Spin magnitudes, exchange tensors and cut normals can vary. The local
  route accepts general finite matrices and whole blocks. A cut that
  separates constituents of a block on any translation is rejected.
  Supply physical positions for those constituents. A raw matrix site
  is indivisible and sits at its assigned position.
* Give one to three independent planes as pairs of a primitive integer
  reciprocal normal $u$ and a real offset $b$. A site is on the positive
  side when $u\cdot(R+r_a)\ge b$. Here $R$ is its integer cell and $r_a$
  its fractional position, even when positions were entered in Cartesian
  coordinates. Place cuts between layers to avoid ambiguity from rounded
  coordinates. Changing the offset can select a different termination.
* A single plane returns entropy per primitive translation cell parallel
  to the interface. Divide by its physical length or area for an entropy
  density in physical units. A chain cut gives the entropy of one boundary.
  In three dimensions use one plane for a surface, two for an edge and
  three for a corner. In two dimensions two planes give a corner.
* `indices` and the Taylor order are independent. Each index must be a
  distinct integer at least two. Fractional indices and the von Neumann
  limit can require nonanalytic terms. Neither is supported.
* Use translations only. Extra observables, excitation requests, explicit
  point-group reduction and splitting a local block are unsupported.
  Compact states are available for `local_product` only.
* `cluster_count` counts translated supports after selection. The numbers
  of crossing supports and nonzero masks before graph reuse are
  `cut_clusters` and `cut_masks`. The actual work is reported as
  `finite_solves` and `cut_contractions` across all worker batches.
  `largest_cluster_states` counts wavefunction rows and
  `largest_density_block` counts rows in the largest density matrix
  used for a single power of the expansion parameter. The result also
  reports `worker_threads` and `forbidden_weight_residual`.
  The cuts and requested indices are in `r["input"]["renyi_entropy"]`.
  The saved format is experimental.

## Counting one edge or corner

For a set of planes $I$, let $F_I$ be the mean entropy of the
$2^{|I|}$ regions formed by intersecting one side of each plane.
At the same relative placement of a cluster and the planes the edge
and corner contributions are

$$
F_{xy}-\tfrac12(F_x+F_y),\qquad
F_{xyz}-\tfrac12(F_{xy}+F_{xz}+F_{yz})+\tfrac14(F_x+F_y+F_z).
$$

The first combination also gives one corner in two dimensions. Each
combination vanishes when any required plane misses the cluster.
For inequivalent regions the result is an orientation average.
For a cubic lattice with equivalent faces, edges and corners the
entropy of a sufficiently large cube of side $L$ in lattice units is
$6L^2a_n+12Ls_n+8c_n$ at fixed expansion order.

Every translated placement that intersects all planes counts once
modulo translations along the intersection. A bond spanning three
layers can contribute three times. For tilted planes the simultaneous
shifts must be in the image of the integer translation lattice. For
example, projections along $(1,1)$ and $(1,-1)$ have equal parity.
The implementation tests the index of the integer column lattice
before counting such shifts.

## How the calculation works

The solver uses the normalized ground-state wavefunction on each
finite cluster. For each distinct bipartition, reshape the coefficient
at order $i$ into a matrix $M_i$ indexed by product states on the two
sides. Then $\rho_k=\sum_{i+j=k} M_i M_j^\dagger$. The smaller subsystem
gives the same entropy. The solver multiplies truncated matrix series,
traces the final product and takes a formal logarithm. It reuses the
same wavefunction for every requested index and every cut on the cluster.

The logarithm makes entropy additive on disconnected products. Sum the
finite entropies over the allowed offsets, including multiplicities,
before subtracting each embedded connected subcluster. A translation
of a child simply reindexes its complete offset sum. This allows the
ordinary scalar linked subtraction. Averaging the density matrices or
taking the logarithm after subtraction would change the observable.

In a trace across replicas each site returns to its initial state over
all copies. For two-level sites in a high-field interaction calculation
the usual flip parity check therefore applies. The
[onsite visit bound](performance.md#onsite-perturbations-in-a-site-expansion) applies to
induced sites. Set `limits={"selection_rules": False}` for a control.

## Local product states

For a bilayer with an interlayer exchange of one, group the two spins on
each rung and expand in the intralayer exchange. A single request for
several indices shares the ground state and the density matrices.

```python
import glc
import glc.experimental as ex

m = glc.model(glc.unit_cell([1, 0], [0, 1]))
a, b = [m.add_spin(0.5, [0, 0]) for _ in range(2)]
m.add_exchange(a, b, [0, 0], 1)
for spin in (a, b):
    m.add_exchange(spin, spin, [1, 0], 1)
    m.add_exchange(spin, spin, [0, 1], 1)

calc = glc.local_product(m, blocks=[[a, b]], order=6)
x, y = ([1, 0], 0.5), ([0, 1], 0.5)
bilayer_line = ex.renyi_entropy(calc, planes=[x], indices=[2, 3])
bilayer_corner = ex.renyi_entropy(calc, planes=[x, y], indices=[2, 3])
print(bilayer_line.series(2).coefficients)
print(bilayer_corner.series(3).coefficients)
```

Here the second Rényi line starts at $3/8$ in order two. The third
Rényi entropy of one corner starts at $-99/512$ in order four.
The same code handles unequal exchanges, general finite local matrices
and oblique cuts. Three reductions apply automatically.

1. A bridge joins two pieces that disconnect when the bond is removed.
   A single use gives zero if each product on that bond has an endpoint
   odd under a symmetry of its detached piece. The symmetry can differ
   between products. Applying it on every replica commutes with the cut
   permutation of whole sites. The solver tests exact signed permutations
   that preserve the reference and interactions. If the test succeeds,
   a support with $m$ bonds and $b$ bridges starts no earlier than
   $m+b$. During growth a path can still close into a cycle, so this
   bound applies to completed supports. The counters are `bridge_rule`,
   `rejected_extensions` during growth and `pruned_bridges` afterwards.
2. Equivalent finite Hamiltonians share one wavefunction within a batch.
   Vertex colors fix the local basis and onsite perturbation. Directed
   edge colors encode the exchange factors. Entropies can be reused
   only when an isomorphism also matches the cut, up to exchanging
   the two sides. Every signed geometric weight and repeated subcluster
   embedding still enters the translated sum.
3. At order $N$ the solver keeps states reachable from the vacuum in
   up to $N$ operations. The usual single-copy return path argument
   would allow only half this depth and does not apply here.
   A nonzero amplitude connects two partial product states, one per side.
   Connected components of these pairs give orthogonal density blocks.
   The solver sums their power traces before taking the logarithm.
   If row $i$ first occurs at order $v_i$, an open product ending at
   rows $i,j$ needs at least $v_i+v_j$ more powers to close the trace.
   This bounds the intermediate matrices without a numerical cutoff.

For a check on small systems set `limits={"selection_rules": False}`
in `glc.local_product` to use the exhaustive solver. To isolate just
graph reuse, set `kernel_cache_bytes` to zero. To keep graph reuse and
bridge pruning but use full product states and dense contractions, set
`compact_states` to `False`. The cluster limit applies during growth,
before final bridge pruning. The support and local workspace limits
remain in effect.

## Validation

The [regression tests](../../tests/test_renyi.py) include a soluble dimer,
long bonds, tilted cuts, mixed local dimensions, multiple workers,
unpruned calculations and the square-lattice example. An independent
ED suite projects the entire finite ground state at complex couplings.
It extracts the constant term of the entropy of closed boxes with
different side lengths, then divides by the number of vertices. Across
24 calculations the maximum absolute error for 552 coefficients was
$1.25\times10^{-16}$ or less.

The [square-lattice reference](https://arxiv.org/pdf/1204.1340#page=2)
describes subtracting the two straight boundaries from the entropies of
two opposite quadrants. Compare twice the single corner above to the
[tabulated corner series](https://arxiv.org/pdf/1204.1340#page=5).
For example the order-four high-field entries are $-7/64$ per corner
and $-7/32$ for that difference. The table below counts each nonzero
coefficient within half a unit of the last printed digit. It includes
only the powers computed here.

| Reference | Quantity for $n=2$ | Last power | Within printed precision | Max. relative difference (upper bound) | Time with 8 workers |
|---|---|---:|---:|---:|---:|
| Table I | High-field line | 12 | 6/6 | $1.76\times10^{-9}$ | 89 s |
| Table III | High-field corner pair | 12 | 5/5 | $3.30\times10^{-9}$ | 469 s |
| Table II | Low-field line | 16 | 0/7 | $3.21\times10^{-5}$ | 6.3 s |
| Table IV | Low-field corner pair | 16 | 1/6 | $1.38\times10^{-7}$ | 31 s |

Times are indicative wall times for separate calls. The high-field
calculation used `limits={"max_clusters": 1_000_000}` for 494,468
interaction clusters. The low-field calculation used 3,792 induced
site clusters. Each corner run also works out the straight-boundary
terms needed for subtraction.

The low-field numbers need a separate precision check. For coordination
$z$ the connected adjacent flip amplitude starts with
$(h/J)^2/[4z^2(z-1)]$. Thus the square-lattice line at fourth order is
$2/192^2=1/18432$, while Table II prints $5.425349\times10^{-5}$.
Frozen-boundary ED on a link and the three-site extensions confirms both
the line and corner through sixth order to within $5\times10^{-16}$.
At eighth order the two-corner coefficient is
$-7.9943809980\times10^{-8}$ compared with $-7.99438098\times10^{-8}$
in Table IV. The discrepancies exceed the last printed half-place.

A second ED calculation checks both low-field series through order
ten. It uses frozen rectangles of up to nine spins, refines the finite
eigenvectors at complex couplings and extracts the slope and intercept
of the entropy of closed squares. At power $2k$ a connected contribution
can involve at most $k$ spins. Taking two finite differences in each
rectangle length counts each bounding rectangle once. The largest
absolute difference from GLC was $3.1\times10^{-21}$ or less.
This supports the computed coefficients through order ten. The
low-field differences at powers 12, 14 and 16 remain unresolved.

For the [simple cubic example](https://arxiv.org/pdf/1407.0084#page=2)
the low-field variable is $x=h/(4J)$. Multiply coefficient $k$ of
the $h/J$ series by $4^k$ before comparing. For one crossing bond
the area starts with $n/[16(n-1)]$ at order two in $J/h$ and
$n/[2025(n-1)]$ at order four in $x$. These checks do not establish
the critical behaviour inferred from longer series.

## Thermal mutual information

```text
ex.renyi_mutual_information(calculation, *, planes, indices=(2,), method='auto', threads=None, progress=None, plan_only=False)
```

`glc.experimental.renyi_mutual_information` expands the mutual information
of the thermal state in ordinary powers of $\beta$. For integer $n\geq 2$ it computes

$$
I_n(A:B) = S_n(\rho_A) + S_n(\rho_B) - S_n(\rho_{AB}),
\qquad S_n(\rho) = \frac{\log \mathrm{Tr}(\rho^n)}{1-n}.
$$

The constant and linear terms vanish. Both reduced states are needed
because the thermal state is mixed. The logarithm is natural.

### A line and a corner

The following square-lattice example uses spin $1/2$, exchange
$S^x S^x + S^y S^y + 4 S^z S^z$ and zero field. The rational calculation
requires a build with GMP. Set `arithmetic="floating"` for a numeric series.

```python
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
exchange = [[1, 0, 0], [0, 1, 0], [0, 0, 4]]
model.add_exchange(a, a, [1, 0], exchange)
model.add_exchange(a, a, [0, 1], exchange)
calc = glc.high_temperature(model, order=11, arithmetic="rational")

x = ([1, 0], 0.5)
y = ([0, 1], 0.5)
thermal_line = ex.renyi_mutual_information(calc, planes=[x])
thermal_corner = ex.renyi_mutual_information(calc, planes=[x, y])
print(thermal_line.series(2).coefficients[2])       # 9/8
print(thermal_corner.series(2).coefficients[4])     # -177/64
thermal_corner.save("corner.json")
restored = ex.ThermalRenyiResult.load("corner.json")
```

Pass a fresh high-temperature calculation without other measurements.
The same calculation can be used for several cuts. The default
`indices=(2,)` computes the purity case. Use `indices=[2, 3, 4]` to share
the Hamiltonian powers. Read each index with `result.series(n)`. This
returns a `Series` in `beta` or an `ExactSeries` whose `coefficients` are
fractions and whose `coefficients_text` are reduced fraction strings.
`glc.Result.load` also recognizes the saved result.

Use one to three independent planes in the fractional coordinates of the
unit cell. The normal must be a primitive integer vector. Points on a
plane belong to its positive side. With one plane the answer is per
primitive cell parallel to the interface. Two planes in two dimensions
give **one signed corner**, averaged over the four quadrants after
removing the two straight interfaces. In three dimensions two planes
give an edge per primitive repeat and three give a corner. Multiplicity
counts only simultaneous shifts realizable by lattice translations.
A convention summing two equivalent corners gives twice this value.

### Method and cost

* `method="auto"` uses open rectangles for a chain or a two-dimensional
  lattice with one spin per cell, one diagonal XYZ exchange along each
  primitive direction between adjacent cells, and no onsite interactions.
  Exchanges on different axes can differ. A connected term that spans a
  $w\times h$ rectangle needs at least $2(w+h-2)$ insertions. With a single
  insertion across a seam, rotate all spins on one side by $\pi$ about
  an axis perpendicular to that spin component. It reverses that term and
  preserves all internal bonds and the replica trace. The contribution
  therefore vanishes. The solver subtracts each smaller rectangle with
  its full placement multiplicity.
* All other supported models use connected interaction clusters with
  subtraction of every connected subcluster embedding. Select
  `method="clusters"` to force this route. An explicit
  `method="rectangles"` raises if the symmetry argument does not apply.
  Arbitrary ordinary quantum spins, fields and mixed exchanges are
  supported by floating and optional quad arithmetic. Rational arithmetic
  follows the ordinary exact thermal restrictions, including spin half,
  diagonal exchange and exact coupling inputs. Use integers or fractions.
  Classical spins, general local spaces, grouped blocks, point-group
  reduction and the $n=1$ limit are outside this interface.
* On each support let $Z=\mathrm{tr}\, e^{-\beta H}$,
  $R_X=\mathrm{tr}_{\bar X} e^{-\beta H}$ and
  $P_X=\mathrm{tr}_X R_X^n$, where each lower-case trace is divided by
  the traced dimension. The solver forms
  $[\log Z(n\beta)+n\log Z(\beta)-\log P_A-\log P_B]/(n-1)$ before
  linked subtraction. Hamiltonian powers can be split by connected
  components in the product basis. All sectors contribute to each reduced
  entry before products are taken. The purity uses one such entry at a
  time. Higher indices require additional reduced matrices and can be
  much more expensive, especially for unbalanced cuts.
* Set `plan_only=True` to inspect `algorithm`, `cluster_count`, `cut_masks`,
  `largest_cluster_states`, `largest_thermal_block`,
  `peak_worker_workspace_estimate` in bytes and `fits_workspace` before
  computing powers. The plan still enumerates supports and builds sparse
  operators, so their limits can stop planning. The estimate covers the
  finite calculation per worker. It excludes the full support inventory,
  retained linked weights and allocator overhead. The example above
  reaches 12 spins and a largest block of 924. At order 12 a $4\times4$
  rectangle enters and the exact workspace estimate exceeds 300 GiB.
* Set `threads` on the call or set `limits` on the calculation. Supported
  limits are `threads`, `max_clusters`, `max_states`, `parallel_enumeration`,
  `sector_blocks`, `max_support_workspace_bytes` and
  `max_local_workspace_bytes`. Rational mode also accepts
  `exact_workspace_bytes` and `exact_kernel` (`"scaled"` or `"gmp"`).
  Worker budgets divide the byte limits among requested threads.
  The automatic integer kernel bounds every power before choosing fixed
  width and switches to GMP when necessary.

The [thermal tests](../../tests/test_thermal_renyi.py) cover direct
finite Gibbs states from independent diagonalization, a soluble Ising
pair, exact and numeric arithmetic, cuts and repeated embeddings,
and agreement between the two enumeration methods.
