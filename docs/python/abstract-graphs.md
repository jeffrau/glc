# Abstract graphs for quantum series

[Response functions](response.md) · [Real-space and momentum-space data](correlations.md)

Use `algorithm="abstract_graphs"` when the same finite Hamiltonian
occurs in many places. This page covers `glc.high_temperature` and
[zero-temperature expansions](#zero-temperature-expansions) with
`glc.high_field`, `glc.ising` and `glc.local_product`. The
usual calculation and result methods apply. Omitting the algorithm lets GLC choose a route. An incompatible explicit selection raises an error.

## Choosing the enumeration

For floating quantum spins, check `result["algorithm"]` after the run.
The input records what you requested. Use `algorithm="clusters"` to
require interaction clusters, or `algorithm="abstract_graphs"` to
require graph enumeration.

* **High temperature.** From order four, GLC considers integer graphs
  on extended networks where a site has at least three neighbours and
  two equal outgoing exchange tensors. The whole measurement must fit
  the integer kernel below. GLC estimates the state count, per-worker
  trace storage and integer range using the order plus the largest
  requested frequency power. It keeps clusters if there are more than
  4,096 possible sequences of bond colours at that depth. Thermal chains
  and finite components usually offer little reuse and stay on clusters.
  Matrix and local-product graph kernels still require explicit graph
  enumeration.
* **High-field hopping.** At orders 4 through 22, the same branching
  test can select induced graphs for first-level excitations, optionally
  with a spin or moment expectation. On an extended path with no branch
  points, GLC also considers graphs when a path of order plus one sites
  has at least 512 product states using the smallest local dimension.
  Compact traversal can then save work even with little graph reuse.
  This choice excludes explicit state caps, multiple excitation levels,
  pairs, dynamical probes and static responses.

Both choices require at least 64 MiB of support workspace. An explicit
positive `max_clusters`, a symmetry search or solver-specific controls
keep the previous route. A count limit measures different objects in
the two enumerations. The estimates guide selection only. Every solver
still checks its own resource limits and reports failures.
Ising expansions have [separate selection rules](#automatic-ising-selection).

## High-temperature Hamiltonians

For floating thermal graphs, the default `limits={"thermal_graph_kernel": "auto"}`
selects a trace kernel once. Inspect `result["kernel"]` to see the choice.

1. Use `integer_marked_graph` when the Hamiltonian, **all measurements**
   and their orders fit the integer kernel, subject to the positive
   frequency moment crossover below. A tensor bond mean can use an
   equal-time trace. A bond susceptibility needs two insertions and
   selects matrices. For derivatives above second order the integer
   kernel needs a conserved uniform source after applying site weights
   and magnetic tensors.
2. Among the remaining requests, those with at least one spin $S\geq 1$
   use [local spin products](#connected-local-spin-products)
   (`local_product_graph`) for orders through 12 if there are no bond
   probes, Fisher measurements or equal-time cumulants. Each requested
   frequency power plus the thermal order must also fit within 12.
   Small finite components follow the matrix rule below.
3. The remaining requests use `matrix_site_graph`. Both floating site-graph
   kernels accept mixed spins, fields, onsite interactions and arbitrary
   real directed exchange tensors, including antisymmetric exchange.

Set `thermal_graph_kernel` to `"integer"`, `"products"` or `"general"`
to require integer, local-product or matrix traces respectively.
For example, an onsite matrix probe on a Heisenberg chain selects
matrices at spin ½ and usually local products at spin 1. Forcing
`"integer"` rejects this probe. Automatic selection checks eligibility
before building the graphs. Arithmetic overflow and workspace failures
still stop the calculation. Rational graph calculations always use the
integer kernel and omit this option.
All three kernels require distinct physical links.

### Small finite components

Outside the integer class, automatic selection prefers matrices when
there is at least one nonzero exchange and **every connected component**
is finite with at most 1,024 states. Count states by multiplying $2S_i+1$
over the sites of one component. A set of decoupled dimers costs one
dimer basis at a time. Shifting a site across cell boundaries leaves
this test unchanged. A path of nonzero exchanges from a site to its
translated image makes the system extended.

This preference applies only when the basis fits `max_states`. Through
thermal order nine, GLC also checks a conservative estimate of the
matrix workspace per worker before choosing matrices. If either check
fails, eligible requests keep local products. At higher thermal orders
the number of product orderings can be prohibitive. GLC lets the matrix
solver check the actual symmetry blocks against the workspace limit.
If that check fails, reduce the thread count or increase
`max_local_workspace_bytes` if memory permits. Explicit kernel choices
always use their own resource checks.

### Automatic selection for higher-spin moments

On an extended lattice with integer-compatible exchange, a positive
frequency moment can make sector traces expensive. Let $N$ be the thermal
order and $k$ the largest requested frequency power. Automatic selection
uses local products for the entire floating request when $k>0$ and
$N+k$ falls in the following inclusive ranges.

| Spin | Exchange and frequency probes | $N+k$ |
|---|---|---|
| 3/2 | Heisenberg, one probe | 5–12 |
| 3/2 | Heisenberg, multiple probes | 6–12 |
| 3/2 | XY or other anisotropic exchange | 4–12 |
| 2 | Any compatible exchange | 4–12 |
| 5/2 and above | Any compatible exchange | Through 12 |

Heisenberg exchange lets the integer kernel share work across spin
components. Products become competitive earlier for XY. These thresholds
estimate the crossover for a cold cache. With repeated requests on the
same graphs the integer cache can change the balance.

An extended lattice has a path of nonzero bonds from a basis site to a
translated copy of itself. Isolated dimers and rings keep integer traces
even if individual bonds cross cell boundaries. Spin ½ and spin 1,
static measurements alone, and requests with only power zero also keep
integer traces. Bond probes, quantum Fisher information and equal-time
cumulants exclude automatic products. The selected kernel's observable,
order and workspace limits still apply.

### Integer exchange graphs

The integer kernel uses

$$
H=\sum_{(i,j)} \sum_{a=x,y,z} J^a_{ij} S_i^a S_j^a .
$$

All sites must carry the same spin, from ½ to 50 in half-integer steps.
Use a common set of spin axes, zero
applied field and no onsite interactions. Heisenberg, XY, XXZ, Ising and
diagonal XYZ interactions are included. Exchange signs, frustration,
coordination, the number of sites in a cell and the lattice geometry can
vary. Each undirected physical edge must occur only once. Different
exchange triples distinguish edges even if they have the same length.
A single exchange scale can have arbitrary units. All tensor entries must
be integer multiples of a common unit with multipliers of magnitude at
most one million and at most 32 distinct nonzero triples. The floating
route tries the exact binary common unit first. If that fails, it looks for
small fractions that round back to each input double exactly. For example,
with a unit first exchange, `0.1`, `0.3` and `1/3` work. The distinct value
`0.1 * 3` fails this test. There is no tolerance for merging nearby values.
When this test fails, floating requests follow steps 2 and 3 above.
Large integer multipliers can hit the 128-bit trace bound before the
nominal order limit.

### General matrix graphs

This ferrimagnetic chain has antisymmetric exchange and a uniform field.
Set `thermal_graph_kernel="general"` to demonstrate the matrix calculation.
With automatic selection, the spin-3/2 sites on this infinite chain favour
[local spin products](#connected-local-spin-products) at this order.

```python
import glc

chain = glc.model(field=[0, 0, 0.4])
a = chain.add_spin(1.5)
b = chain.add_spin(0.5, [0.35])
exchange = [[1, 0.2, 0], [-0.2, 1, 0], [0, 0, 0.8]]
chain.add_exchange(a, b, [0], exchange)
chain.add_exchange(b, a, [1], exchange)
calc = glc.high_temperature(chain, order=3, algorithm="abstract_graphs",
                            limits={"thermal_graph_kernel": "general"})
calc.add_expectation("x", glc.spin("x"))
calc.add_susceptibility("x", spatial=True)
result = calc.run()
assert result["kernel"] == "matrix_site_graph"
chi = result.susceptibility("x", momentum=[0.23])
```

Each graph contains all internal bonds. Its colours preserve local
dimensions, onsite matrices, directed exchanges and the selected sources.
The solver takes the ordinary finite thermal trace once per graph.
For spatial measurements it maps each marked site or oriented bond into
the parent before subtracting a child. Each embedding then supplies the
physical separation and the reader includes the basis offsets.

The matrix kernel supports thermodynamics, means, uniform and spatial
Kubo response, equal-time covariance, frequency moments, quantum Fisher
information (`calc.add_quantum_fisher_information(probes)`) and single-source field derivatives, including nonconserved
sources. The ordinary quantum spin, moment, onsite and bond probes apply.
Use the standard solver for equal-time cumulants beyond the integer
kernel's conserved cases. No thermal graph kernel accepts thermal Rényi
requests, local matrix models or quad precision.

For thermal order $N$, the matrix pressure and uniform onsite sources
need up to $N$ sites, and bond sources up to $N+1$. An equal-time pair
or Fisher measurement can reach $N+1$ sites plus one per bond marker.
A frequency power $k$ adds $k$ sites. The induced catalogue has a hard
limit of 23 vertices. State and workspace limits often intervene much
earlier. The full dimension is the product of $2S_i+1$ over the vertices.
Graph reuse can help when the same decorated graph occurs many times.
With many distinct couplings, compare the ordinary solver at low order
before increasing the cutoff.

For matrix graphs, `result["abstract_graphs"]` counts topologies,
embeddings and connected subtractions in the pressure and uniform
response pass. Its workspace estimate is the largest dense trace
workspace in that pass. Each spatial measurement has separate statistics.
The integer graph cache option has no effect on the matrix pass.

### Connected local spin products

The floating `"products"` kernel handles the same spin Hamiltonians as
the matrix kernel. It is most useful when the dimensions of the
individual spins make the full graph Hilbert space expensive. For
example, the following square lattice has two different spin lengths,
a uniform field and directed exchange.

```python
import glc

m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[.25, -.1, .3])
m.add_spin(2)
m.add_spin(.5, [.5, .5])
J = [[.8, .213, .07], [-.22, .7, .18], [.17, .09, .65]]
m.add_exchange(glc.neighbours(m.cell), J)
c = glc.high_temperature(m, order=6, algorithm="abstract_graphs",
                         limits={"thermal_graph_kernel": "products"})
c.add_observable("M", glc.spin([.5, -.3, .63]))
r = c.run(threads=1)
assert r["kernel"] == "local_product_graph"
chi = r.susceptibility("M")
```

The products kernel supports thermodynamics, means, uniform and spatial
Kubo responses, ordered connected equal-time products, frequency moments
and single-source field derivatives. Spin, moment, Hermitian onsite
and oriented bond probes can have basis-dependent weights and need not
commute with the Hamiltonian. Request products explicitly for bond probes.
Use `"general"` for quantum Fisher information. The C++ products option
sets both `Limits::abstract_graphs` and `Limits::thermal_products`.

For example, using the same lattice at a lower order, request both
orientations by keeping the two probes separate. The result stores
displacements, so changing the momentum requires no new traces.

```python
c = glc.high_temperature(m, order=3, algorithm="abstract_graphs",
                         limits={"thermal_graph_kernel": "products"})
ops = {"x": glc.spin("x"), "y": glc.spin("y")}
c.add_expectation(ops)
c.add_susceptibility("x", "y", spatial=True)
c.add_covariances()
c.add_frequency_moments(ops, powers=[0, 1, 2])
r = c.run(threads=1)
pair = r.covariance("x", "y", momentum=[.23, .17])
response = r.susceptibility_at("x", "y", delta=[1, 0])
second = r.frequency_moment("x", 2, "y", momentum=[.23, .17])
```

**How it works.** Write each oriented exchange as a sum of at most three
products of single-site operators,

$$
- H_{ij} = \sum_a S_i^a \otimes \left(-\sum_b J_{ij}^{ab} S_j^b\right).
$$

A normalized trace of an ordered string factors over the sites. The
Cartesian index for each bond occurrence ties its two factors together.
The solver takes the logarithm by removing disconnected parts from
symmetrized moments of labelled occurrences. It counts repeated terms
with their factorials and sums only connected contributions that use
every site of a graph. This incorporates the subgraph subtraction.
A scalar part of an onsite term contributes once on its singleton.
All other one-letter traces vanish. Cyclic rotations of local traces
share tables. The solver keeps complex values until the traces on
all vertices have been multiplied.

For a spatial measurement the two labelled probes carry their positions
through the trace and the embedding. Equal-time products keep them
adjacent in the ordered trace. Kubo response averages over their relative
positions. Frequency power $k$ uses the alternating binomial weights
of the nested commutator. This preserves complex cross correlations
and odd powers. A moment through $\beta^N$ needs $N+k$ Hamiltonian
insertions at most. The limit is $N+k\leq12$ for each requested power.

**Costs and limits.** The implementation allows thermal orders 2 through
12. Energy and static susceptibility end at one lower power of β.
The count of orderings can grow factorially. A local trace table for
a site hit by $d$ exchange insertions has at most $3^d$ entries.
On a small finite system the matrix size stops growing with the order.
This is why [automatic selection](#small-finite-components) favours
`"general"` on coupled dimers and small rings.
A large spin can now pass admission even when the full basis would
exceed `max_states`. Ordering costs can still be substantial.
Compare timings on a shared order before increasing the cutoff.

Inspect `result["abstract_graphs"]` for `connected_multisets` (groups
of interaction and probe occurrences), `trace_orderings` (representatives
contracted after grouping) and `largest_workspace_bytes`. The
`largest_product_dimension` and `subtractions` counters are zero because
there is no cluster basis or separate child pass. `max_states` limits
product bases only. Use `max_local_workspace_bytes` for the local tables
and `max_support_workspace_bytes` and `max_clusters` for the graph catalogue.

## Thermal measurements

This table describes the integer kernel. For the other floating kernels,
see [General matrix graphs](#general-matrix-graphs) and
[Connected local spin products](#connected-local-spin-products).

| Quantity | Floating | Rational |
|---|---|---|
| Log partition function, energy, heat capacity and entropy | Yes | Yes |
| Spin or magnetic moment means | Zero by symmetry | Zero by symmetry |
| Static susceptibility of a specified sum | Including nonconserved directions | Including nonconserved directions |
| Higher derivatives of log Z | One conserved uniform source | One conserved uniform source |
| Connected equal-time products and full real-space pairs | Spin and moment probes | Spin and moment probes |
| Static Kubo susceptibility by displacement or at arbitrary momentum | Spin and moment probes | Spin and moment probes |
| Equal-time cumulants | Conserved uniform spin or moment sums | Unavailable |
| Mean of a selected bond or weighted sum of bonds | Bilinear tensors | Unavailable |
| [Quantum Fisher information](frequency-moments.md#quantum-fisher-information) | Spin and moment probes | Spin and moment probes |
| Thermal frequency moments | Spin and moment probes | Spin and moment probes |
| Bond responses, arbitrary onsite matrices and Rényi measurements | Unavailable | Unavailable |

A uniform z source is conserved if every bond has equal x and y couplings.
The condition is on the operator after applying the site weights, magnetic
moment conversion and g tensors. For a conserved source the kth field
derivative of log Z equals $\beta^k$ times its kth equal-time cumulant.
A nonconserved or staggered rational source uses ordered Kubo insertions
for the second derivative. Higher derivatives require conservation and uniformity.

For `calc.add_cumulants({"Z": glc.spin("z")}, orders=[2, 4])` read
`result.cumulant("Z", 4)`. A request through β to power $N$ must fit
the thermal limit at $N+k$ for each requested cumulant order $k$.
Odd cumulants vanish. The calculation uses the largest needed even order
and removes the exact initial powers of β. Look up the internal order in
`result["thermal_cumulants"]["trace_order"]`. Spatial measurements in the
same request keep their own order. An additional trace, when needed,
appears under `result["abstract_graphs"]["cumulant_pass"]`.

Both routes accept multiple source directions, site masks, mixed
pairs and different magnetic g tensors. All real-space displacements and
basis offsets are retained, so one calculation supports subsequent
momentum projections. With floating arithmetic you can take complex linear combinations. Neutron intensities
and second-moment lengths use the same equal-time readers and their usual
conditions. For a specific exchange handle `link`, request
`calc.add_expectation("B", glc.bond_operator(link.bond, 1))` and read
`result.expectation("B")`. This contracts the tensor with the equal-time
pair at the bond displacement. Mixed-axis terms vanish by π rotations.
The mean goes through $N-1$ and uses the equal-time order limit. Use
the general matrix kernel or the standard solver for `add_observable` on a
bond, a bond susceptibility or an equal-time product of two bonds.

## Quantum XY example

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
xy = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
model.add_exchange(glc.neighbours(cell), xy)
calc = glc.high_temperature(model, order=6, algorithm="abstract_graphs")
calc.add_expectation({"x": glc.spin("x"), "z": glc.spin("z")})
calc.add_susceptibility("x", spatial=True)
calc.add_susceptibility("z", spatial=True)
calc.add_covariances()
result = calc.run()
q = [0.17, 0.29]
sxx = result.variance("x", momentum=q)
chi_xx = result.susceptibility("x", momentum=q)
t_chi_xx = chi_xx.shifted(-1)
assert result["algorithm"] == "abstract_graphs"
assert (sxx.order, chi_xx.order, t_chi_xx.order) == (6, 5, 4)
```

A Fisher request alone uses the thermal limit of 16 for spin ½ and 12 for spin 1 and above.
Its two insertions retain every split of the Hamiltonian powers. They can
require more work than the equal-time trace. Combining requests keeps the
order limits of every requested measurement.

For thermal order $N$, the structure factor is known through $\beta^N$.
The static Kubo integral has a leading $\beta$ and is known through
$\beta^{N-1}$. Therefore request order $p+2$ for $T\chi$ through
exchange power $p$ in units where $k_B=1$. At high orders use separate
requests for the two measurements. The limits below refer to the
requested thermal order, including the two source insertions for Kubo.

| Spin | Thermal order | Maximum when requesting equal-time data |
|---|---|---|
| ½ | 2–16 | 14 |
| 1 and above | 2–12 | 10 |

These limits bound index sizes and integer kernels. Some inputs reach a
resource limit or become expensive earlier. Classical XY uses its own classical kernels.

## Exact spatial rows and frequency moments

This example requires [GMP](getting-started.md#quadruple-precision-and-gmp).
For the square XY model above, the following calculation keeps the
displacement coefficients as reduced fractions. The example uses the
spin density along z, whose uniform sum commutes with this Hamiltonian.

```python
from fractions import Fraction

calc = glc.high_temperature(model, order=4, algorithm="abstract_graphs",
                            arithmetic="rational")
probes = {"z": glc.spin("z")}
calc.add_expectation(probes)
calc.add_susceptibility("z", spatial=True)
calc.add_covariances()
calc.add_frequency_moments(probes, powers=[0, 1, 2])
r = calc.run()
assert r.correlation("z", "z")[0] == Fraction(1, 4)
chi_nn = r.susceptibility_at("z", delta=[1, 0])
m2_nn = r.frequency_moment_at("z", 2, delta=[1, 0])
assert r.frequency_moment("z", 2).coefficients == (0,) * 5
m2_q = r.frequency_moment("z", 2, momentum=[0.17, 0.29])
```

In rational mode request the full tables. Omit `momenta` and `pairs`
when adding equal-time data. Supply real rational weights for linear
combinations. `correlation` returns a tuple of fractions.
`susceptibility_at` and `frequency_moment_at` return an `ExactSeries`.
All three translate the second probe and apply no cell divisor. For
example, `("z", 1)` selects just basis site 1 of channel z.

A Fourier projection uses the stored site coordinates and the usual
positive phase. If every contributing phase is a real sign, the result
stays exact. Other momenta give numerical series, with complex values
for ordered pairs. Saved rows remain rational in both cases.
At nonzero q, even a conserved uniform spin can have nonzero moments.

For [frequency moments](frequency-moments.md), the largest requested
power $k$ increases the support bound to $N+k$, at most 16 for spin ½
and 12 for spin 1 and above. Power zero uses the equal-time limit. Positive powers
use the sector kernel throughout. Its cost can rise sharply because the
word kernel sums the orderings needed separately for a commutator.
In integer energy units put $P=-H$. Before normalization the trace at
order $n$ contracts two columns with the signed weights

$$
\sum_{a=0}^k(-1)^a {k\choose a}
\operatorname{Tr}(P^{n+k-a} A^\dagger P^a B).
$$

The same columns serve all powers. The reported
`thermal_frequency_moments.calculations` entries describe that shared
work. Read `shared_trace_order` to see the largest support order.
The returned moment coefficients still end at $\beta^N$.

## Counting and tracing

The following details apply to the integer thermal kernel.

The algorithm grows abstract connected simple graphs by adding a bond.
A hash is a prefilter for exact colour-preserving isomorphism. The finite
trace includes repeated use of the same bond. A singly used bridge with
no probe on one side vanishes by the independent spin-axis rotations of
that side. This gives lower bounds on the powers needed for a graph and
for each marked pair. At equal time the two insertions form one product.
For Kubo the trace sums all placements of the two separate insertions.

One trace kernel streams integer Hamiltonian columns in magnetization
or parity sectors. It subtracts each connected proper bond subset with
its actual vertex map. For larger graphs with few independent cycles a
second kernel enumerates bond multiplicities and connected operator
products directly. The global rotations by π around the spin axes
eliminate mixed-axis spin correlations. Equivalent axes share a trace.
When a transverse direction is rotated to z, the Hamiltonian can acquire
pair flips. The parity sectors then include all the corresponding
transitions. For spin 1 and above the coincident product can itself depend on
temperature.

For $S>1$, rescaling the ladder basis gives integer lowering and raising
coefficients $2S-t$ and $t$ at level $t$. The trace uses forward and
transposed powers to cancel that rescaling. On larger graphs with
few repeated insertions, the connected word kernel instead traces
local spin products and counts compatible orderings. It also treats the
second derivative for a conserved uniform source by summing all pairs
of marked vertices. Higher derivatives, positive frequency moments and
Fisher measurements still require sector traces.

Only injective embeddings are counted. Extra lattice bonds between
chosen sites are allowed. A scalar one-colour Bravais calculation counts
leaves by subtracting collisions. Spatial measurements instead collect
ordered marked displacements before dividing by the full automorphism
count. This accounts for symmetries that move or exchange the marks. The
standard Fourier convention uses $+2\pi i q\cdot(R+r_b-r_a)$.

Inspect `result["abstract_graphs"]` for generated, active and embeddable
graphs, sector and connected-word traces, subtractions, and counts by
number of distinct edges. Embedding counts are decimal strings. They
refer to retained supports. A change in measurement or maximum order can
change the number retained. Both arithmetic modes give the spin axes and
timing for each pass. Graph counts describe the catalogue for one pass.
Trace counts and `phase_seconds` sum over passes. `kernel_cache` reports
reuse of reduced graph weights between compatible requests in one
calling thread. Set `kernel_cache_bytes=0` to disable reuse.

`max_clusters` bounds generated graphs. `max_states` limits the product
basis when a sector trace is used. The word kernel has no product basis.
`max_local_workspace_bytes` and `max_support_workspace_bytes` budget
trace scratch and graph storage respectively. Rational requests use
`exact_workspace_bytes` and `exact_retained_bytes`. These are solver
estimates and exclude Python, output and cache storage. Use `threads`
to choose workers. The optional symmetry enable flag is accepted for
compatibility. Graph isomorphism and embedding counts are intrinsic to
this algorithm and do not require a crystal symmetry search.

## Zero-temperature expansions

Use `algorithm="abstract_graphs"` to force graph enumeration on a floating calculation.
These expansions can use directed, anisotropic and mixed-spin interactions
and local reference Hamiltonians. The diagonal exchange and equal-spin
conditions apply only to the integer thermal kernel.

| Reference | Excitation space |
|---|---|
| `glc.high_field` | First local excitation and full spin pairs, including double occupancy when allowed |
| `glc.ising` | Spin excitations and pairs with the frozen exterior and diagonal interactions in the reference |
| `glc.local_product` | Selected single-block levels and pairs on different blocks |

### Automatic Ising selection

For floating Ising energy or ordinary level-one hopping, with an optional
mean alongside hopping, orders 8 through 22 can select `abstract_graphs`
automatically. GLC looks for a periodic network with a site that has at
least three neighbours and two matching outgoing edge and destination
colours. At orders six and seven the threshold is three matching links.
Colours include the rotated interactions, reference energies and
any measured operator. This is a cost estimate. A chain or a network of
distinct links can have little reuse. The selector requires site graphs and
at least 64 MiB of support workspace. The usual resource limits still apply.

Auxiliary fields, standalone means, explicitly selected levels, responses,
dynamical probes, pair sectors and other arithmetic keep their existing
dispatch. To compare algorithms use `algorithm="sites"` or
`algorithm="abstract_graphs"`. Read `result["algorithm"]` for the path used.
For the reference traversal set `limits={"induced_optimizations": False}`.
With an explicit graph algorithm this retains graph enumeration and switches
off the new deletion, placement and compact spin kernels.

Both `sites` and `abstract_graphs` select compact numerical kernels
within each eligible spin calculation. No extra option is required. In
`result["induced_kernels"]`, `indexed_operators` counts matrices built
with row numbers from state discovery. `reused_components` counts solves
that took component labels from matrix assembly. For real hopping,
`tiled_sectors` counts components using the small folded or overlap
products and `gathered_sectors` counts components that collected incoming
transitions at least once. These counts can overlap. The
selection conditions
depend on the actual matrix, precision, active rows and available memory.

### Measurements

All three routes compute ground energies, means, one-particle hopping and
weights. Onsite operators and oriented bonds work in `add_observable`,
`add_static_structure_factor`, `add_static_response` and
`add_dynamical_structure_factor`. An operator can act across two blocks.
A measured link can be absent from the perturbation. The graph records its
orientation and retains its anchor through subtraction. The static response
can include a quadratic contact. Its wavevector modulates the linear
insertion only.

Use `add_two_particle()` for the full irreducible interaction. Each matrix
element carries both endpoints of its incoming and outgoing states through
subtraction. Reordering either pair during embedding also moves its anchor.
Use the usual `pair_bound_series` or `pair_spectrum` readers. The bare
sector must be separated from the excluded states. For example, a
two-flip state can be degenerate with four flips on an Ising support.
The graph reduction cannot resolve that resonance.

### Limiting the number of occupied blocks

Both the default interaction clusters and `algorithm="abstract_graphs"`
use the same occupation test for `local_product` one-particle hopping and
two-particle interaction matrices. Omit `occupation_bound` for automatic
selection. Set it to `True` to require the proof before building the
catalogue or to `False` to disable this optimization.

```python
import glc

m = glc.model(field=[0, 0, .25])
a = m.add_spin(.5)
b = m.add_spin(.5, [.5])
m.add_exchange(a, b, [0], 1)
m.add_exchange(a, a, [1], .3)
m.add_exchange(b, a, [1], .3)
c = glc.local_product(m, blocks=[[a, b]], order=8,
                      algorithm="abstract_graphs", limits={"occupation_bound": True})
c.add_two_particle()
r = c.run()
assert r["occupation_bound"]["applied"]
assert r["occupation_bound"]["max_vertices"] == 6
```

The two contacts between adjacent dimers sum to a total spin on the
first dimer coupled to one spin on the next. The first dimer must be
excited for the coupling to act. Changing just one contact can invalidate
the proof. Use `c.add_excitations()` in place of `c.add_two_particle()`
for the one-particle matrix alone.

The test applies equally to general local matrices. Each endpoint of
a link must be occupied on at least one side of every transition, and
a link can change the occupation of at most one endpoint. A hop between
an occupied and an empty block changes two occupations. All local levels
above the unique vacuum count as occupied, including virtual levels
outside the requested multiplet. GLC sums the products on each translated
link before testing. It checks vacuum contractions in the physical basis
and the compiled transitions without a numerical zero tolerance. A
one-block perturbation can seed its own site and costs one insertion.

On a connected support of $v$ vertices a block empty at both ends of
a path has to become occupied and empty again. A block occupied at just
one end must change at least once. For $k$ particles at each end this
requires at least $2v-2k$ insertions. Joining paths at equal intermediate
states preserves the count through the normalization, including the
lower-sector corrections. A spectator disappears only after the
lower-body and proper subgraph contributions are subtracted. At
order $n$ it therefore suffices to build graphs with
$v \le k+\lfloor n/2\rfloor$. This bound leaves the intermediate
states of each finite calculation unrestricted by the particle count.
GLC can also skip a graph if no choice of $k$ starting vertices can
reach all its blocks along permitted directions of activation.

The abstract solver limits the size of the graph catalogue. With
`algorithm="clusters"`, the same example limits the number of distinct
translated blocks during growth. A new interaction between two existing
blocks can still close a loop. GLC tests reachability after growth because
adding an interaction can make another block reachable.

Read `r["occupation_bound"]` for `applied`, `reason`, `max_vertices` and
the number of `skipped_graphs` that failed the reachability test.
The ordinary solver also reports `rejected_extensions`, counting growth
attempts above the vertex limit before deduplication.

Automatic selection falls back if a proof exceeds its budget, the
reference vacuum cannot be certified exactly, the bare energies cannot
be separated across all supports, or the graph carries probe insertions.
The existing resonance and resource guards remain in effect. Disabling
`selection_rules` or `reference_certificate` disables automatic selection.
For abstract graph pairs, `pair_reduction=False` also disables it. A forced request raises
an error in these cases. This option is specific to the local product
excitation calculation and does not accelerate separate response passes.

### Reducing pair calculations

Within this optional algorithm, full pair calculations use
`limits={"pair_reduction": True}` by default. Set it to `False` to run
the original graph recursion and subtraction on the same model. Omit
the option on other algorithms and on calculations without pairs.

For a product reference, a connected term on $n+1$ vertices at power
$n$ uses every edge of a spanning tree once. When each interaction has
a zero vacuum block on each endpoint, an unmarked leaf gives zero.
If the interaction also preserves occupation parity, the edges that
change both occupations must have exactly the boundary specified by
the incoming and outgoing pair. This test can rule out more entries.
A whole graph can be skipped only if the lower sectors also vanish
and bare energy separation has been established. If occupation number
is conserved and every occupied local level is retained, the three
sectors close and the interaction is linear in the perturbation.

Those support tests require a hard-core model with all occupied levels
retained and no extra observable. Diagonal Ising interactions in the
reference, local double occupancy and incomplete multiplets use the
general support bound. The wave calculation can still skip unreachable
incoming columns. It includes returns through the effective Hamiltonian
and lower-sector overlaps. The normalization preserves the same
projective cluster-additive transformation (PCAT) as the reference.
Graph permutations preserve both directions of every link and the
local basis. Hermitian conjugation reverses the displacement. The
solver restores the full ordered interaction before returning it.

Inspect `pairs["two_particle"]["reduction"]` on the reduced route.
`screened_graphs` counts supports tested, `zero_graphs` counts whole
solves avoided, and `excluded_position_pairs` counts ordered positions
before assigning flavours. `representatives` and `expanded_rows` count
linked rows before geometric embedding. `wave_solves` counts finite
solves using the endpoint route and `skipped_columns` counts omitted
virtual row and column combinations across powers. `linear` identifies
the exact number-conserving shortcut. All tests are conservative.
For example, large permutation groups fall back to Hermiticity alone
and dense components wider than 64 columns keep dense waves.
Omitted exact zeros may have appeared as tiny roundoff rows previously.

For a separate full-spectrum measurement use
[`glc.experimental.frequency_moments`](ground-moments.md). The signed
powers include inverse moments and the equal-time connected product at
zero. The same graph selection applies to this experimental entry point.

```python
import glc
from glc.experimental import frequency_moments

chain = glc.model(field=[0, 0, 2])
s = chain.add_spin(0.5)
link = chain.add_exchange(s, s, [1], [[1, 0, 0], [0, 0.7, 0], [0, 0, -0.4]])
bond = glc.bond_operator(link.bond, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
calc = glc.high_field(chain, order=4, algorithm="abstract_graphs")
moments = frequency_moments(calc, {"edge": bond}, powers=[-3, -1, 0, 2])
inverse = moments.frequency_moment("edge", -3, momentum=[0.173])
calc.add_two_particle()
pairs = calc.run()
```

For pair weights, isolated-pair projectors, coupled sectors, auxiliary
fields, entropy, quad or rational arithmetic use an appropriate existing
solver. Keep graph reduction enabled. For ordinary Ising energy or hopping, spatial
symmetry can reduce the placement work when the operation preserves every
directed colour exactly. All signed displacements are restored. Leave
crystal symmetry disabled on the other explicit graph routes.
Unsupported explicit requests raise an error.

### Ordered square antiferromagnet

The two spins below form a magnetic cell. The four bonds join different
sublattices. The reference retains the longitudinal exchange exactly.

```python
import glc

m = glc.model(glc.unit_cell([1, 0], [0, 1]))
m.add_spin(0.5, [0, 0])
m.add_spin(0.5, [0.5, 0.5])
m.add_exchange(glc.neighbours(m.cell), 1)

calc = glc.ising(m, axes=[[0, 0, 1], [0, 0, -1]],
                 order=5, algorithm="abstract_graphs")
x = glc.spin("x", weights=[1, -1])
q = [0.17, 0.29]
calc.add_dynamical_structure_factor({"x": x})
calc.add_static_structure_factor({"x": x}, momenta=[q])
calc.add_static_response(x, wavevector=q)
result = calc.run()
chi = result.static_response().susceptibility
assert result.hopping and result["abstract_graphs"]["topologies"]
assert result["static_calculation"]["method"] == "inverse_moment"
```

For a linear Hermitian source $A$, the default static calculation uses the
full reduced resolvent. Write $M_{-1}(R)$ for its connected matrix element
between source cells separated by $R$, summed over the components of $A$.
The field susceptibility per cell without a contact is

$$
\chi(q) = 2\lambda^{2a}\sum_R \cos(2\pi q\cdot R)\,\mathrm{Re}\, M_{-1}(R).
$$

The exponent $a$ is `a_power`. Both signs of the momentum enter, including
when the Hamiltonian breaks reflection symmetry. The first derivative
uses the mean of $A$ only at reciprocal lattice vectors. A contact adds
$\lambda^b\langle B\rangle$ to the energy curvature at every momentum.
Contact and equal-time terms use separate direct passes. The reported
counts sum the work of those passes and the moment calculation.

To compare the same coefficients, set `method="direct"` or
`method="inverse_moment"` in `add_static_response`. The direct method
differentiates the energy on each graph. Both methods weight the source
anchors with $\cos(2\pi q\cdot R)$ for each cell separation. Specify sublattice
signs or real weights in the probe. Generic wavevectors need unshifted
blocks. The ordered structure factor retains complex
products and includes basis offsets in its Fourier transform. The two
measurements can use different momenta in the same request.

### Gap in a closed field channel

For a single block per cell with at most 16 levels, a separate
`gap=True` request selects the [inverse-response method](response.md)
with abstract support enumeration. Its channel and isolation checks
still apply. Only integer and half-integer wavevector components are
supported. Use the hopping matrix to examine other momenta or branches.

```python
import glc

m = glc.model(glc.unit_cell([1, 0], [0, 1]))
a = m.add_spin(0.5, [0, 0, -.25])
b = m.add_spin(0.5, [0, 0, .25])
m.add_exchange(glc.neighbours(m.cell), 1)           # rungs
m.add_exchange(glc.neighbours(m.cell, shell=2), 1)  # planes
calc = glc.local_product(m, blocks=[[a, b]], order=6,
                         algorithm="abstract_graphs")
calc.add_static_response(glc.spin("x", weights=[1, -1]),
                         wavevector=[0.5, 0.5], gap=True)
response = calc.run().static_response()
gap, chi = response.gap, response.susceptibility
```

### Graph reuse and limits

These three zero-temperature routes share a catalogue of connected
induced site graphs. Each site can represent a spin or an entire block.
A graph includes all interactions within its chosen sites. Growing a
graph streams embeddings of its parent, adds a neighbouring site and
tests every contact. The catalogue stores a representative of each
exactly coloured graph. Successive stabilizers give one embedding per
physical placement up to translations. Connected proper vertex subsets
supply the child maps for subtraction. The solver checks that powers
below the support minimum cancel before removing roundoff. A failed
cancellation stops the calculation. Hopping endpoints, transitions
and both vertices of a correlation stay labelled through that step.
Their displacements are read from each embedding during assembly.

The shared induced catalogue can cache maps for connected single-site
deletions. Composing those maps reaches every connected subset. A subset
counts once for each placement in the parent, however many deletion
sequences reach it. With insufficient scratch space GLC labels each subset
directly. Placement histograms similarly fall back to streaming the images.

For spin site calculations `result["induced_kernels"]` records direct
`deletion_maps`, parents using the cache (`composed_parents`), parallel
parents and placements, compact operator builds, parity-packed sectors,
sectors omitted by the linked bound and metric orders saved across blocks.
See the normalization proof.

For the numerical spin site kernel on abstract graphs,
`max_support_workspace_bytes` covers the whole catalogue and the graph
weights needed at the same time. Smaller graphs supply weights for later
subtractions. At the largest size actually generated, no larger graph
can use those weights, so only one batch counts. Direct static response
uses the same rule and counts the peak across successive source and
contact passes. Each pass releases its weights before the next begins.

Set `limits={"worker_batch_size": 1}` to minimize the final batch at the
cost of parallelism. By default the optimized spin kernel schedules up to
16 graphs per worker in each batch. The reference traversal and direct
static response use two per worker. Smaller batches cannot reduce the
storage for the catalogue, the earlier weights or a single finite solve.
The budget is an estimate for these data structures. Process memory also
depends on solver workspaces, caches and the requested output.

Integer thermal graphs use bond subsets, where an additional interaction between
two chosen sites can be absent. The isolated pole also needs bond subsets.
It enumerates connected spanning subsets inside each induced support and
retains bond signs for the inverse-response subtraction. This distinction
matters on lattices with loops.

Inspect `result["abstract_graphs"]` for topologies, embeddings and
subtractions. The direct static calculation reports its own counts in
`result["static_calculation"]`. The catalogue accepts at most 23 vertices
in its support bound. Graph count, support storage, local Hilbert space
and workspace limits can intervene earlier. A reduction in placements
stored does not reduce the dimension of a single finite Hamiltonian.
For isolated poles the cost of retaining wave histories can dominate.
