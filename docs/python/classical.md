# Classical high-temperature series

[Python guide](../python-interface.md) · [Hamiltonians](hamiltonians.md) · [Response functions](response.md)

Choose the local spin space when constructing the model
and pass it to `glc.high_temperature`. This gives thermodynamics, uniform
response functions, real-space correlations and static structure factors.
The [square-lattice script](../../examples/python/classical_square.py)
compares Ising, planar and Heisenberg unit spins by setting `components` to 1, 2 or 3.

## A square Ising ferromagnet

Take $H=-\sum_{\langle ij\rangle}\sigma_i\sigma_j$ with one sign
$\sigma_i=\pm1$ per square-lattice site and $k_B=1$.

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
bonds = glc.neighbours(cell)
m = glc.model(cell, spin=glc.classical_ising())
m.add_exchange(bonds, -1)
calc = glc.high_temperature(m, order=8)
calc.add_observable("m", glc.spin("z"))
print(calc.describe())
r = calc.run(threads=1)
print(r.log_partition().coefficients)
print(r.susceptibility("m").coefficients)
```

The first terms per site are
$\log Z/N_s=\log 2+\beta^2+5\beta^4/6+\cdots$ and
$\chi/\beta=1+4\beta+12\beta^2+104\beta^3/3+\cdots$.
The susceptibility array starts at power zero with a zero. At order eight
it ends at $\beta^7$, giving $\chi/\beta$ through $\beta^6$.

## Choosing a classical solver

For classical spins, `glc.high_temperature` chooses the algorithm after
you specify the measurements. Omit `algorithm` or use `algorithm="auto"`.
The first example uses the vertex-renormalized solver.

| Request | Automatic choice |
|---|---|
| Thermodynamics, uniform sources and field derivatives | `renormalized` |
| Real-space or momentum-resolved susceptibility, covariance or static structure factor, even at zero momentum | `clusters` |
| Any control specific to ordinary clusters | `clusters` |

To reproduce a calculation with a particular solver, select it explicitly.

```python
ordinary = glc.high_temperature(m, order=6, algorithm="clusters")
vertex = glc.high_temperature(m, order=6, algorithm="renormalized")
print(ordinary.describe(), vertex.describe())
print(r["algorithm"], r["classical"]["kernel"])
```

`r["algorithm"]` gives the choice for the thermodynamic series. For example,
the Ising model above reports `renormalized` and `renormalized_scalar`.
The equal-time pass reports its own kernel under
`r["static_calculation"]["classical"]["kernel"]` when it evaluates marked clusters.

The controls `threads`, `max_clusters`, `max_local_workspace_bytes` and
`max_support_workspace_bytes` work with either algorithm. Supplying
`classical_reference`, `xy_currents`, `selection_rules`, `thermal_graphs`,
`thermal_orbits`, `thermal_parallel_prepare`, `parallel_enumeration` or
`kernel_cache_bytes` selects ordinary clusters in automatic mode, even
if the value is `False` or zero. A forced solver rejects incompatible
requests. Resource limits and numerical errors always stop the calculation.

Python accepts `"ordinary"` as an alias for `"clusters"`. Native requests
use `expansion.algorithm`. Omitting the key selects automatic behavior,
including when rerunning an older request. Specify `"clusters"` to reproduce
the old ordinary calculation. Loading a saved result preserves its series.

The compatibility wrapper remains available with
`import glc.experimental as ex`.

```text
ex.renormalized_high_temperature(m, *, order, field_order=2, arithmetic=None, symmetry=None, limits=None)
```

It retains the `"experimental_renormalized"` request and result labels.
For new work, use `glc.high_temperature` with `algorithm="renormalized"`
to select the same method.

## Vertex-renormalized series

Signs, planar spins, Heisenberg spins and general unit vectors can share a cell.

For example, consider a square lattice with different exchange tensors
on the two bond directions. Each spin has three components. The first
matrix includes an antisymmetric exchange in the $xy$ plane.

```python
import glc

square = glc.unit_cell([1, 0], [0, 1])
site = square.add_site([0, 0])
vector_model = glc.model(square, spin=glc.classical_heisenberg())
vector_model.add_exchange(site, site, [1, 0], [[-1, 1, 0], [-1, -1, 0], [0, 0, -1]])
vector_model.add_exchange(site, site, [0, 1], [[-1, 0, 0], [0, -1, 1], [0, -1, -1]])

vector_calc = glc.high_temperature(vector_model, order=6, algorithm="renormalized")
vector_calc.add_observable("m", glc.spin("x"))
vector_result = vector_calc.run(threads=1)
print(vector_result.susceptibility("m").coefficients)
print(vector_result["classical"]["kernel"])
```

As in the ordinary expansion, order six gives $\log Z$ through power six,
$\chi$ through power five and $\chi/\beta$ through power four.
The projected model, source convention, physical units and result accessors
are shared. For exact arithmetic pass `arithmetic="rational"` on a build
with GMP.

- `renormalized_scalar` handles two-valued signs. A model containing any
  continuous spins uses `renormalized_vector`. Both accept finite-range
  exchanges, local frames, fields, local $g$ matrices, and on-site
  polynomials, including odd powers.
- Pressure, energy, heat capacity and entropy are available with or
  without sources. Use the usual spin, moment, on-site or bond probes.
  The ordinary rules for multiple sources, selected responses and
  higher single-source field derivatives apply.
- The solver builds graphs of local cumulants and sums their placements.
  Distinct cumulants can occupy the same site. A block is a graph with
  no articulation vertex, including the single bond. Attaching blocks
  at a vertex is summed by a series recurrence. Graph isomorphism and
  the bipartite test work independently of the spatial symmetry option.
- With one basis site and identical projected matrices in both directions
  on all bonds, displacement tables count walks. Otherwise the calculation
  keeps the directed tensor labels of each placement. Reversing a bond
  transposes both its exchange and its source matrices.
- Vector calculations use Cartesian component counts. They include
  anisotropy throughout the series. Dense tensors, inequivalent bonds,
  and many components can increase the cost sharply. Begin at a low order
  and inspect `result["phase_seconds"]` before increasing it.
  `result["classical"]["component_reflections"]` counts the individual
  component sign reversals preserved by every projected term and requested
  source. They allow exact zeros to be discarded.
- Vector models also use symmetries of each abstract block to group
  placements and repeated bonds before summing spin components. A
  relabelling moves basis sites, directed matrix labels and multiplicities
  together. The matrices include all source channels. This step works
  even with spatial symmetry disabled. In `result["classical"]`,
  `multiplicity_terms` counts assignments before grouping and
  `component_sums` counts the sums actually evaluated. The implementation
  uses direct enumeration for trivial groups, groups with more than 128
  permutations or insufficient workspace for the complete list.
  This fallback retains all contributions.
- `cluster_count` counts simple blocks before assigning repeated lines.
  `classical.blocks_by_size` starts at one edge. `classical.monomials`
  counts terms collected before evaluating the series. These quantities
  differ from the ordinary solver's embedded support counts.
- At pressure order $p$, a diagram can contain at most one block with
  more than $p/2$ exchange lines, counting repeated lines. The solver
  first dresses vertices with smaller blocks, including the equality
  case. It then evaluates each larger term once with these vertices.
  `classical.streamed_block_terms` counts the collected monomials in
  this final pass. `classical.cached_vertex_products` counts shared
  products retained for the recurrence, including products for marked
  vertices. The full polynomial still occupies support memory.
- Workers combine equal terms using integer multiplicities. The
  `classical.polynomial_accumulator` diagnostic reports `boost_flat`
  when the Boost flat hash table is available at build time and
  `std_unordered` otherwise. Both sort and merge the terms in the
  same order before evaluating the pressure. More workers can require
  more support memory because each worker collects its own terms.
- The accepted limits are `threads`, `max_clusters`,
  `max_support_workspace_bytes` and `max_local_workspace_bytes`.
  The first memory estimate covers topology, placements and polynomials,
  the second covers series arithmetic. Allow extra memory for allocator
  overhead and variable-length numbers. The default block limit is
  100,000. Raise it explicitly for large calculations. The input order
  limit of 32 does not predict a practical order. Checked 64-bit graph
  and walk counts can also limit the run.
- For floating and quad inputs the vertex recurrence uses 192 binary
  digits internally to reduce cancellation. Model projection and output
  retain the requested arithmetic. Compare with rational results when
  cancellation could dominate.

## Choose a spin space

```text
glc.classical_ising(*, axis=(0, 0, 1))
glc.classical_planar(*, normal=(0, 0, 1))
glc.classical_heisenberg()
glc.classical_spin(n, *, embedding=None)
```

Each physical spin $\mathbf S_i=P_i\mathbf s_i$ has unit length.
The local vector $\mathbf s_i$ has $N_i$ components, and the columns
of $P_i$ embed it in the common $D$-dimensional spin coordinates.
The number of periodic lattice directions is independent of $D$.

| Choice | Physical spin |
|---|---|
| `classical_ising` | One of the two directions along the normalized axis |
| `classical_planar` | Uniform on the unit circle perpendicular to the normalized normal |
| `classical_heisenberg` | Uniform on the unit sphere in three dimensions |
| `classical_spin(n)` | The same defaults for `n=1,2,3`, then the unit sphere in $D=n$ |

Pass a real $D\times N_i$ array as `embedding` for other subspaces.
Require $P_i^T P_i=I$ within $10^{-12}$ per entry in floating arithmetic
or exactly with rational arithmetic. A named axis or normal can have
any nonzero length. Supply an explicit embedding to use $D=1$ or $2$.
Use `glc.spin_components(D)` for a polynomial in the physical coordinates.
A local plane's normal leaves its azimuth free. Specify any preferred
azimuth through physical vectors in the polynomial.

For example, the following chain alternates local signs and planar spins.
It uses the same oriented tensor in both directions along the chain.
Transposing the tensor would change the interaction.

```python
x, y, z = glc.spin_components()
chain = glc.model(field=[0, 0, 1])
u = chain.add_spin(glc.classical_ising(axis=[1, 1, 1]), g=2)
v = chain.add_spin(glc.classical_planar(), position=[0.5], onsite=(x*x-y*y)/4)
J = [[1, 1, 0], [-1, 1, 0], [1, 0, 1]]
uv = chain.add_exchange(u, v, [0], J)
chain.add_exchange(v, u, [1], J)
response = glc.high_temperature(chain, order=4)
response.add_observable({"M": glc.moment("x"), "B": glc.bond_energy(uv)})
mixed = response.run()
print(mixed.expectation("B").coefficients)
print(mixed.susceptibility("M", "B", per="cell").coefficients)
print(mixed["classical"]["components"])
```

Use `spin=` for a common descriptor or a mapping from site handles.
`sites=` accepts a complete map of descriptors or `glc.spin_site`
specifications. A scalar exchange or $g$ means a multiple of $I_D$.
All sites share $D$ and may have different $N_i$.

GLC counts each link once. For a tensor $J_{ij}$ it contracts
$\mathbf s_i^T(P_i^T J_{ij}P_j)\mathbf s_j$. The projected tensor
can be rectangular. A field contributes
$-\mu_B\mathbf B_i^T g_i P_i\mathbf s_i$. The site field overrides
the global one. The onsite potential adds $U_i(P_i\mathbf s_i)$.
For $D=3$ real products of `sx`, `sy` and `sz` on two sites are also
supported. Contributions on the same physical link add.

## Convert an existing quantum model

```text
glc.as_classical(m, *, spin=None, onsite=None)
glc.as_classical_ising(m, *, axis=(0, 0, 1), onsite=None)
glc.as_classical_planar(m, *, normal=(0, 0, 1), onsite=None)
glc.as_classical_heisenberg(m, *, onsite=None)
```

```python
q = glc.model(cell, spin=0.5)
q.add_exchange(bonds, -1)
q.set_onsite(a, -z**2/5 + (x*x-y*y)/20 + z**6/100)
signs = glc.as_classical_ising(q)
plane = glc.as_classical_planar(q)
sphere = glc.as_classical(q)
for model in (signs, plane, sphere):
    print(glc.high_temperature(model, order=4).run().energy.coefficients)
```

Conversion retains the **original polynomial**. For instance,
$S_z^2$ is $1/4$ times the identity at quantum spin half. Its classical
value is one for a sign along $z$, zero in the $xy$ plane and variable on
a sphere. A matrix alone cannot specify which function was intended.
Replace it explicitly with `onsite={a: z**2}` or omit that site's
potential with `onsite={a: None}`. Other sites inherit their potentials.

Conversion copies the couplings, $g$, fields and `mu_b`. It keeps the
physical handles and shares the cell. If the original model grows, convert
it again. For local axes or normals pass a complete mapping from handles
to vectors. For mixed spins use `glc.as_classical(q, spin=specs)` with one
descriptor per site, all in $D=3$. The default is Heisenberg.

**There is no automatic factor of $S$ or $S(S+1)$.** To represent a
length $L_i$ multiply the exchange by $L_i L_j$, the moment by $L_i$
and each degree-$k$ potential term by $L_i^k$. Convert physical spins
before any block grouping. Placed blocks, arbitrary matrix sites and
mixed quantum and classical models are unsupported.

## Read thermodynamics and responses

Ising signs have counting measure. Each continuous sphere has unit
total measure. At $\beta=0$ each sign contributes $\log 2$ to the cell
entropy, each continuous spin zero. Continuous entropy is relative to
this measure. Exact results store the constant separately as `log_offset`.

For $H(t)=H-\sum_a t_a Q_a$ and thermal order $p$, write $L=\log Z$
in the requested normalization. Results default to a physical site.
Use `per="cell"` for the translation cell or `r.energy_per_cell` for energy.

| Result | Definition | Last power of $\beta$ |
|---|---|---|
| `r.log_partition()` | $L$ | $p$ |
| `r.energy` | $-L'$ | $p-1$ |
| `r.heat_capacity()` | $\beta^2 L''$ in units of $k_B$ | $p$ |
| `r.entropy()` | $L-\beta L'$ in units of $k_B$ | $p$ |
| `r.expectation("m")` | $\partial_m L/\beta$ | $p-1$ |
| `r.susceptibility("m", "b")` | $\partial_m\partial_b L/\beta$ | $p-1$ |
| `r.field_derivative("m", k)` | $\partial_m^k L$ including the factorial | $p$ |

Use `glc.spin` for a projection, `glc.moment` to include $\mu_B g$,
`glc.onsite` for one polynomial per site, `glc.bond_energy` for selected
exchange terms or `glc.bond_operator` for independent tensors on declared
links. Directions and site weights retain their magnitudes. A probe may
use a declared link even when its projected exchange vanishes.

Floating calculations accept several sources with all mixed second
derivatives. With one source, use `field_order` for higher derivatives.
Here the fourth derivative starts at $-2\beta^4$ per spin.

```python
nonlinear = glc.high_temperature(m, order=6, field_order=4)
nonlinear.add_observable("m", glc.spin("z"))
fourth = nonlinear.run().field_derivative("m", 4)
assert fourth.coefficients[4] == -2

if glc.has_exact:
    exact = glc.high_temperature(m, order=8, arithmetic="rational")
    exact.add_observable("m", glc.spin("z"))
    print(exact.run().log_partition().coefficients)
```

Rational calculations require GMP and accept one source. Use integers,
`Fraction` or `Decimal` for physical parameters, including frame entries.
Normalization must remain rational. An axis `[3, 4, 0]` works. For
`[1, 1, 1]` use floating arithmetic. For a plane with an irrational
automatically chosen basis, supply explicit rational columns if available.

## Equal-time correlations and structure factors

A probe specifies what to measure. Use the same `glc.spin`,
`glc.moment`, `glc.onsite` or bond operator as for a uniform response.
To measure all your named observables in real space and at selected
momenta, add `add_covariances` before the run.

```python
line = glc.model()
site = line.add_spin(glc.classical_ising())
link = line.add_exchange(site, site, [1], -1)
equal = glc.high_temperature(line, order=5)
equal.add_observable({"sign": glc.spin("z"), "bond": glc.bond_energy(link)})
equal.add_covariances(momenta=[[0], [0.25]])
spatial = equal.run()
print(spatial.connected_correlation("sign", "sign", [5]))
print(spatial.variance("sign").coefficients)
print(spatial.variance("sign", momentum=[0.25]).coefficients)
print(spatial.correlation("bond", "bond", [2]))
print(spatial.connected_correlation("bond", "bond", [2]))
```

For this ferromagnetic Ising chain, the correlation at distance $d$
is $\tanh^{|d|}\beta$. At distance five it first appears in the last
coefficient. The zero-momentum variance is $\exp(2\beta)$ and the
quarter-zone value is $1/\cosh(2\beta)$. The two separated bond energies
have a raw correlation $\tanh^2\beta$ and zero connected correlation.

For just the equal-time data, give `add_static_structure_factor` an
explicit selection. This avoids computing field derivatives for these
probes. Choose one of the two routes per calculation.

```python
only = glc.high_temperature(line, order=5)
only.add_static_structure_factor({"sign": glc.spin("z")})
direct = only.run()
print(direct.variance("sign", momentum=[0.25]).coefficients)
```

The connected covariance uses $\langle A^\ast B\rangle -
\langle A^\ast\rangle\langle B\rangle$. A translation $R$ between
components contributes phase $e^{2\pi i q\cdot(R+r_B-r_A)}$.
The positions are physical site coordinates or translated bond midpoints.
You can evaluate other momenta later from the saved real-space data.
See [ordered products](response.md#ordered-products) for complex
combinations and the normalization per site or cell.

**Order matters.** Classical variables commute, so at zero momentum
$\chi_{AB}=\beta C_{AB}$. At thermal order $p$ a uniform source gives
$C_{AB}$ through $\beta^{p-2}$. The equal-time calculation inserts both
operators without factors of $\beta$, giving $C_{AB}(q)$ through
$\beta^p$ at any momentum. It requires floating arithmetic.

The first equal-time query on a live floating result with named
observables can start this extra calculation. In automatic mode it uses
ordinary clusters and keeps the original thermodynamic series. An explicit
`algorithm="renormalized"` rejects this query. Save the result after the
query if you need the correlations later. Loading a result never starts
a solve. See [when a query starts a calculation](response.md#when-does-a-query-start-a-calculation).

## Spatial and spin symmetries

Pass `symmetry=True` for spatial operations that leave the ambient spin
coordinates fixed. In three ambient dimensions, `action="axial"` ties the
spin to the crystal axes. `signed_permutations` and `spin_space` search for
combined spatial and spin actions. The latter uses the projected fields and
exchanges to suggest rotations. Discovery can miss operations, especially
when only a higher-degree anisotropy distinguishes directions. All these
searches require spglib.

```python
import glc

if glc.has_spglib:
    cell = glc.unit_cell([1, 0], [0, 1])
    cell.add_site([0, 0])
    lattice = glc.model(cell, spin=glc.classical_ising())
    lattice.add_exchange(glc.neighbours(cell), -1)
    calc = glc.high_temperature(lattice, order=6, symmetry=True, algorithm="clusters")
    calc.add_observable("z", glc.spin("z"))
    print(glc.symmetry(calc.request())["verified_operations"])
    uniform = calc.run()
    print(uniform["symmetry"]["clusters_reused"])
```

For any ambient dimension $D$, `action="explicit"` accepts lattice
generators with a global $D\times D$ orthogonal `spin` matrix each.
The spatial `rotation` uses three fractional coordinates including the
inactive embedding axes. Supply generators in `symmetry` with `enabled=True`.
Each generator is checked independently. Include additional products if you
want the reducer to try those maps too. No spglib installation is needed.

For each site the proposed operation must map its unit sphere, plane or
axis onto that of the destination site. GLC substitutes the induced change
of local variables into all projected polynomials, reversing tensor legs
when needed. Source and equal-time passes retain only operations preserving
each named probe. A rotation mixing two requested channels can therefore
reduce reuse. Positions and Fourier phases are evaluated in the original
cell. Exact series require exact agreement of projected coefficients.
Automatic spin rotations in rational calculations use signed permutation
matrices. Other rational orthogonal matrices can be supplied explicitly.

The following spatial reduction applies to ordinary clusters. The
vertex solver checks requested symmetries and uses the graph symmetries
described above for its block sums.

When the verified operations form a closed group of distinct maps on
the interactions, GLC grows one representative per spatial orbit. It checks
closure up to a common cell translation. A stabilizer can leave a cluster
unchanged, so the number of distinct embeddings can be smaller than the
group size. The scalar calculation uses that number. The spatial calculation
reconstructs each distinct placement with its original probe labels and
cell displacement before evaluating Fourier phases. Both calculations
subtract every occurrence of each connected subcluster.

To check a result, set `limits={"thermal_orbits": False}`. This grows all
translation classes and checks for a previously evaluated symmetry image
at the grouping step. GLC also uses this path for incomplete sets of
operations. Specify `symmetry=False` to disable spatial reuse entirely.
Each pass makes its own decision because the probes can restrict different
symmetries. The same rules apply to all supported classical spin dimensions.

With multiple workers, GLC prepares graph keys and symmetry lookups in
bounded batches and records cache entries in the original serial order.
This also speeds up graph classification when symmetry is off. Set
`limits={"thermal_parallel_prepare": False}` to do this step serially.
`parallel_enumeration` controls the earlier growth step separately.
`thermal_graphs=False` disables topological graph reuse.

## Check cost and scope

The ordinary solver (`algorithm="clusters"`) integrates monomials using
independent unit-sphere moments,
including the onsite potential and sources before contracting bonds.
All-Ising models automatically use scalar sign parity, including in fields
or with site-dependent axes. Translations and exact equivalence of
colored graphs reduce the number of evaluations. You can also request
verified point-group reduction as described above.

For planar spins the ordinary solver uses `xy_currents` for thermodynamics and uniform
source derivatives when every projected exchange is a scalar times the
two-dimensional identity. Strengths and signs can vary from bond to bond.
Local fields, linear spin and moment probes, additive constants and scalar
bond probes are supported. The check includes every source and uses exact
equality in the chosen arithmetic. An anisotropic tensor, nonlinear onsite
term or a mixture of spin dimensions selects the general moment calculation.
The check is made in each site's intrinsic coordinates after projection.

The planar calculation expands in Fourier harmonics of the angles. A bond
transfers an integer harmonic from one site to the other. The uniform circle
integral at each site keeps only zero net harmonic, including any contribution
from a field or probe. At thermal order $p$ the largest possible harmonic is
$p$, so this introduces no angular discretization or adjustable cutoff.
To compare with the Cartesian calculation set `limits={"xy_currents": False}`.
The separate calculation of spatial correlations and structure factors
continues to integrate Cartesian monomials.

Inspect `r["classical"]` for the selected kernel, embeddings, effective
fields, projected links, support counts by size, graph evaluations,
cache hits and estimated workspace. `r["phase_seconds"]` reports elapsed
time by phase. `r["classical"]["worker_seconds"]` sums work across threads.

Inspect the reduction for the example above.

```python
result = uniform if glc.has_spglib else spatial
info = result["classical"]
print(result["cluster_count"], info["stored_supports"], info["evaluated_weights"])
print(info["orbit_enumeration"], info["grouping_workers"])
```

`cluster_count` and `supports_by_size` count all translation classes,
including the images reconstructed by symmetry. `stored_supports` counts
retained representatives. `evaluated_weights` counts the remaining finite
calculations after graph reuse. For the separate equal-time pass the same
diagnostics appear under `r["static_calculation"]["classical"]`, with
`marked_supports` giving the expanded count. The `max_clusters` limit and
the progress callback refer to the stored inventory during growth, including
intermediate supports needed to place the probes. Very small batches and
tight workspace budgets can use one grouping worker.

Use `limits` with `max_clusters`, `kernel_cache_bytes`,
`max_support_workspace_bytes` and `max_local_workspace_bytes`. The support
budget covers the inventory, cache and linked weights. The local budget
covers shared moments and divides the remainder among workers. These estimates
exclude some allocator overhead and temporary objects. `max_states` has no
meaning here. Orders 2 through 32 fit the representation. Reachable orders
depend strongly on coordination, tensor density, polynomial degree and
number of probes.

For a small diagnostic, set `limits={"classical_reference": True}` to
expand the full finite polynomial before integrating. This grows quickly.
Set `thermal_graphs=False` or `selection_rules=False` inside `limits` to
check graph reuse or enumeration pruning separately.

The equal-time calculation counts placements of the two operators as
well as interaction graphs. Inspect `r["static_calculation"]["classical"]`
for their counts, workspace estimates and phase timings. The order-eight
square Ising example with one equal-time spin component needs 125,752
marked supports, exceeding the default cluster limit. For that run pass
`limits={"max_clusters": 350000}` to `glc.high_temperature`. This limit
also covers intermediate graphs during enumeration.

Frequency moments, dynamics and zero-temperature calculations remain
outside the classical interface.

## Choosing an order

For a first run use order six. Compare successive orders on the same
model and inspect the times above before committing to a large run.
The following timings and precision checks used `algorithm="clusters"`.
The timings are in seconds for a square lattice with unit nearest-neighbour
ferromagnetic exchange, zero field and a single uniform spin source on a
16-core Ryzen 9 9950X with 16 requested workers.

| Thermal order $p$ | Last power of $\chi/\beta$ | Ising | Planar | Heisenberg |
|---:|---:|---:|---:|---:|
| 10 | 8 | 0.43 | 1.10 | 13.8 |
| 12 | 10 | 7.25 | 14.7 | 300 |
| 14 | 12 | 142 | — | — |

Dashes indicate unmeasured cases. These floating-point runs used
`limits={"max_clusters": 16_000_000, "max_support_workspace_bytes": 16 << 30,
"max_local_workspace_bytes": 8 << 30}`. Only raise limits after checking
available memory. The order-14 Ising run used 4.2 GiB peak resident memory.

Use [rational arithmetic](accuracy.md#when-to-request-rational-arithmetic)
when small coefficients matter. For the planar square magnet at order
12, the last coefficient of $2\chi_{xx}/\beta$ differed from its exact
value $2608499/184320$ by $6.95\times10^{-12}$ in floating arithmetic.
For an Ising chain with unit ferromagnetic exchange, $\chi/\beta=e^{2\beta}$.
At order 32 the floating calculation even lost the sign at power 30.
The rational calculation recovered $2^{30}/30!$ in 0.13 seconds.
