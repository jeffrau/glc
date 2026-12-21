# Ground-state Rényi entropy

[Python guide](../python-interface.md) · [References](references.md) · [Validation](#validation)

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
  point-group reduction and compact state selection are unsupported. The
  result contains `cluster_count`, `cut_clusters`, `cut_masks`,
  `largest_cluster_states`, `worker_threads` and `forbidden_weight_residual`.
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

The solver uses the normalized ground-state wavefunction on the full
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
onsite visit bound applies to
induced sites. Set `limits={"selection_rules": False}` for a control.
The state reduction based on a single vacuum return path does not apply.
The dense wave and contraction storage scales with the full product
dimension times the order. The largest matrix dimension for the reduced
density is at most the square root of that product. Check the cluster
and workspace limits before raising the order. Dense storage, the number
of cut masks and cluster enumeration can all become limiting.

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
