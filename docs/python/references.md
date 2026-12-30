# Choosing a reference

[Python guide](../python-interface.md) · [Building Hamiltonians](hamiltonians.md) · [Worked spectrum](getting-started.md#dispersion-coefficients-and-energies)

Which part of the physics should be present at order zero? Consider
again a spin-half chain with successive exchanges 1 and 0.3. There is
no physical magnetic field. We can start from alternating classical
spins, isolated spins in chosen fields, or exact singlets on strong
bonds. The Hamiltonian needs to be specified only once.

## Compare three ground-state expansions

Run these blocks in order in a new Python session.

```python
import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([0.5])
m = glc.model(cell, spin=0.5)
strong = m.add_exchange(a, b, [0], 1)
weak = m.add_exchange(b, a, [1], 0.3)

z = [0, 0, 1]
axes = {a: z, b: [0, 0, -1]}
fields = {a: [0, 0, 1], b: [0, 0, -1]}

ising = glc.ising(m, axes=axes, order=3)
polarized = glc.high_field(m, reference_fields=fields, order=3)
dimers = glc.local_product(m, blocks=[[a, b]], order=3)

for calc in (ising, polarized, dimers):
    result = calc.run(threads=1)
    print(result["backend"], result["algorithm"], result.energy_per_cell.coefficients)
```

Every row expands $H(\lambda)=H_0+\lambda(H-H_0)$. The following
coefficients multiply $\lambda^n$ in the energy **per two-spin cell**.

| Reference | $n=0$ | $n=1$ | $n=2$ | $n=3$ |
|---|---:|---:|---:|---:|
| Ising | −0.325 | 0 | −0.85583333 | 0 |
| Independent fields | −1 | 0.675 | −0.13625 | −0.111875 |
| Strong dimers | −0.75 | 0 | −0.0084375 | −0.0006328125 |

The reference determines both the constant and the first correction.

- **Ising.** Keep $S_i^z S_j^z$ on both sets of links. The antiparallel
  spins give $-(1+0.3)/4$ per cell. $V$ is transverse exchange and has
  zero expectation in this product state.
- **Independent fields.** Here $H_0=\sum_R(-S_{Ra}^z+S_{Rb}^z)$.
  This produces the same spin directions as the Ising reference. Each
  spin gains $1/2$ from its field. The first correction includes removal
  of that field, giving $1-0.325=0.675$.
- **Strong dimers.** Keep the full exchange within each cell. Its ground
  state is a singlet with energy $-3/4$. The weak exchange has zero
  expectation between independent singlets.

Why is the Ising second-order correction so large? Flipping an
antiparallel pair on a strong link costs only 0.3 because the two
neighbouring weak links become parallel. The matrix element is $1/2$.
A weak-link flip costs 1 with matrix element $0.3/2$. Together these
give $-(1/2)^2/0.3-(0.3/2)^2/1$. Starting from singlets includes the
strong-link fluctuations already at order zero.

At $\lambda=1$ the three Hamiltonians coincide. Their cubic polynomials
need not agree there. Check stability with order and, when possible,
compare with an independent reference or [extrapolation](extrapolation.md).

## Which constructor fits the model?

In the table, ordinary spins can have arbitrary finite spin, onsite
matrices, local magnetic fields and exchange tensors. A model containing
named operator products uses the local representation.

| Constructor | Degrees of freedom | Expansion point and measurements |
|---|---|---|
| `glc.high_temperature(m, order=n)` | Quantum spins, placed blocks, matrices and mixtures | Full trace at $\beta=0$. Thermodynamics, expectations, source responses and floating equal-time probes. |
| `glc.high_temperature(m, order=n)` | [Classical unit spins](classical.md) | Independent sphere integrals or sign sums at $\beta=0$. Thermodynamics, source responses and floating equal-time correlations. |
| `glc.ising(m, axes=axes, order=n)` | Ordinary spins | Diagonal environment in local spin axes. Ground observables and supported excitation sectors. |
| `glc.high_field(m, order=n)` | Ordinary spins | Physical onsite terms. Ground observables and excitations about a product of local ground states. |
| `glc.local_product(m, order=n)` | Spins, grouped spins, placed blocks, matrices and mixtures | Independent local systems. Ground observables and excitations from selected local levels. |
| [`glc.nlce(m, order=n, temperatures=grid)`](nlce.md) | Quantum spins, blocks and local matrices | Numerical cluster sums at the specified temperatures. Set `ground_state=True` in place of the grid to solve the physical ground state on each cluster. |

All constructors take keyword-only options after the model. See the
[NLCE signature and cluster schemes](nlce.md) for numerical calculations.
The four perturbative constructors are

```text
glc.high_temperature(m, *, order, field_order=2, algorithm=None, arithmetic=None, symmetry=None, limits=None, backend=None)
glc.high_field(m, *, order, reference_fields=None, algorithm=None, arithmetic=None, symmetry=None, limits=None)
glc.ising(m, *, axes, order, auxiliary_field=None, algorithm=None, arithmetic=None, symmetry=None, limits=None, reference_branch=None)
glc.local_product(m, *, order, blocks=None, strong=None, block_origins=None, symmetry=None, limits=None, wave_storage=None, algorithm=None, reference_exchanges=None, internal_symmetry=None, arithmetic=None)
```

They return a calculation. Add
measurements to it before calling `run`. A model with an admissible
ground-state expansion can still have a resonance in an excitation sector.

## High-temperature expansion

`glc.high_temperature` expands $\ln Z$ in powers of $\beta=1/(k_B T)$
about $\beta=0$, where every state has equal weight. Both the strong
and weak bonds of the [alternating chain](#compare-three-ground-state-expansions)
enter the same trace $Z=\mathrm{Tr}\,e^{-\beta H}$. There is no need to
choose a reference state.

For a first calculation, follow the [square antiferromagnet example](getting-started.md#a-square-antiferromagnet-at-high-temperature).

### Comparing thermal backends

For classical spins leave `backend` unset. The model selects sign sums
when every spin has one local component and sphere moments otherwise.
The [classical algorithm](classical.md#choosing-a-classical-solver) defaults
to vertex renormalization for uniform measurements. Spatial measurements
and controls specific to ordinary clusters select ordinary clusters.
Use `algorithm="renormalized"` or `algorithm="clusters"` to choose explicitly.

For ordinary quantum spin exchange, `backend=None` selects the spin implementation.
Use `backend="local"` for an independent calculation on the same spins.
Matrix spaces, placed blocks and named products select the local backend
automatically. `backend="spin"` rejects these models.

```python
hot = glc.high_temperature(m, order=4).run(threads=1)
other = glc.high_temperature(m, order=4, backend="local").run(threads=1)
print(hot.heat_capacity().coefficients[2])
print(other.heat_capacity().coefficients[2])
```

Both give $3(1^2+0.3^2)/32=0.1021875$ per spin. The factor $1/2$
relative to the sum over the two links comes from the two spins in a cell.
[First calculations](getting-started.md#read-the-coefficients) explains
why thermal series from one run can have different known orders.

Use `field_order=4` for the [first four field derivatives of the log partition function](response.md#higher-field-derivatives)
with a single named observable. The thermal order must be at least four.

## Ising expansion

`glc.ising` uses the diagonal part of the Hamiltonian in a basis defined
by local spin axes. For a Heisenberg antiferromagnet with spins pointing
alternately along $+z$ and $-z$, each bond contributes
$J S_i^z S_j^z$ to $H_0$. The perturbation
$\lambda J(S_i^x S_j^x+S_i^y S_j^y)$ flips antiparallel pairs.

The [ordered moment example](observables.md#ordered-moment-in-an-ising-expansion)
shows how these flips reduce the staggered magnetization.

### Ising axes and a longitudinal shift

`axes=` specifies the direction of the reference spin on each site.
Supply unit three-vectors in site order or a mapping keyed by site handles.
Use a cell large enough to repeat the chosen pattern. GLC keeps the
diagonal part of the physical Hamiltonian in those local bases,
including the diagonal exchange with the surrounding spins.

Before expansion, GLC checks whether another pattern repeating in this
cell has lower energy under $H_0$. If so, it rejects the reference even at
order zero. Equal-energy patterns are allowed. Up to 65,536 candidate
patterns the comparison is exhaustive. For a projection that enters only
linearly it suffices to check its two extreme values. In larger searches
GLC checks global reversal and single-site relaxation. This screen can miss
lower states in a larger cell or other minima of a large search. The
finite-cluster stability and resonance checks still apply. With an
auxiliary field the screen uses the shifted $H_0$.

To follow the **same ordered phase** on both sides of a field derivative
or to compare competing phases, explicitly pass `reference_branch="formal"`.
The JSON key belongs in `expansion`. This skips only the cell screen for
floating Ising energies and expectations. Finite-cluster stability and
denominator checks still apply. The result records `reference_branch` as
`"formal"` and may describe a metastable phase. Do not interpret such
a series as an unconditional ground-state prediction.

The optional `auxiliary_field=t` changes the split. With
$A=\sum_i t_i\mathbf n_i\cdot\mathbf S_i$,

$$
H_0=H_{\rm diag}-A,\qquad V=H-H_{\rm diag}+A.
$$

Here $t_i$ is an energy. Use one real number for all sites or one per
basis site in insertion order, or a mapping keyed by site handles.
Omission and all zeros give the ordinary split. With `calc.run()`, a
nonzero shift requires the floating induced-site algorithm
and supports energy, [one onsite or bond expectation](observables.md#transverse-observables-with-an-auxiliary-field)
and ordinary one-particle excitations. It excludes explicit level
selections, responses and pair sectors.

[Experimental coupled spectra](experimental.md#ising-references-and-auxiliary-fields)
support the same shift on interaction clusters with dynamic probes. Pass
the calculation to `glc.experimental.coupled` and omit `algorithm`.

```python
single = glc.model(field=[0, 0, 2], mu_b=0.5)
spin = single.add_spin(0.5, g=2)
shift = glc.ising(single, axes={spin: z}, order=3, auxiliary_field=1)
shift.add_excitations()
shifted = shift.run(threads=1)
print(shifted.energy.coefficients)           # (-1.5, 0.5, 0.0, 0.0)
print(shifted.band_series([0]).coefficients) # (3.0, -1.0, 0.0, 0.0)
```

The physical splitting is $\mu_B g B=2$. The reference splitting is
3. The linear correction subtracts the auxiliary energy, so the physical
gap is exactly 2. See [auxiliary fields](../python-interface.md#auxiliary-longitudinal-ising-field)
for the complete restrictions.

## High-field expansion

`glc.high_field` starts from independent spins. In a uniform field along
$z$, for example, $H_0=-h\sum_i S_i^z$ with $h>0$ gives a fully polarized
ground state. Exchange enters at first order in $\lambda$. In the
[polarized chain example](excitations.md#a-magnon-on-a-polarized-chain),
transverse exchange lets a single reversed spin move along the chain.

### Physical and independent fields

Without `reference_fields`, `glc.high_field` places all physical
onsite terms, including crystal fields and Zeeman terms, in $H_0$.
It requires a unique local ground state. Calling this form on the
zero-field chain above fails because a free spin has two degenerate
states.

With `reference_fields=`, supply one finite nonzero three-vector
$\mathbf h_i$ per site, as a sequence or a mapping. Now

$$
H_0=-\sum_i\mathbf h_i\cdot\mathbf S_i,\qquad V=H-H_0.
$$

These vectors already have energy units. GLC applies neither $g$ nor
$\mu_B$ to them. All physical onsite terms and exchanges are in $V$.
This differs from an Ising shift, which retains the diagonal exchange
in $H_0$. A separate reference field can change the unperturbed
degeneracies and the convergence of a series. It provides no guarantee
that a separated pole survives to $\lambda=1$.

## Local-product expansion

`glc.local_product` treats each site or block as an independent quantum
system at $\lambda=0$. Each must have a unique ground state. Their
product is the ground state of $H_0$, even when the spins within a block
are entangled.

For a single block per cell, [inverse response](response.md#susceptibility-and-a-selected-gap-from-inverse-response)
is an optional algorithm for the susceptibility and the isolated excitation
selected by one onsite field. It checks the symmetry of every interaction.

For the [alternating chain](#compare-three-ground-state-expansions),
`blocks=[[a, b]]` puts the strong exchange inside each dimer. The
reference state is a product of singlets and the exchange between
dimers is $0.3\lambda$. The [isolated dimer example](getting-started.md#start-from-isolated-dimers)
follows the triplet as the dimers are coupled.

### Dimers across a cell boundary

To group $b_R$ with $a_{R+1}$, translate the second member of the block.
Each basis site must appear exactly once in the partition, counting all
images as the same basis site. The grouping is repeated periodically.

```python
crossing = glc.local_product(
    m, order=3, blocks=[[b, a.at([1])]], strong=[weak],
    block_origins=[[0.75]],
)
print(crossing.site_map()["sites"][0])
crossed = crossing.run(threads=1)
print(crossed.energy_per_cell.coefficients[:2])  # approximately (-0.225, 0)
```

The record for $a$ contains `block=0`, `constituent=1` and
`image=[1, 0, 0]`. The chosen origin is the midpoint of $b$ and the
translated $a$ in the cell's input convention. Each block defaults to
its first member's position if `block_origins` is omitted. Changing the
origin preserves the physical positions.

Here the handle named `weak` selects the 0.3 bond for $H_0$, which gives
$-3(0.3)/4=-0.225$ per cell. The unit exchange now belongs to $V$.
This covering deliberately expands in the larger coupling. It illustrates
the geometry and is a poor starting point for the physical chain.

| `glc.local_product` option | Assignment |
|---|---|
| Omit `blocks` | Each existing spin, matrix space or placed block is one vertex. |
| Supply `blocks` and omit `strong` | All exchanges inside each translated block enter $H_0$. |
| Supply `strong=[...]` | Only the listed internal exchanges enter $H_0$. All other exchanges enter $V$. An exchange crossing a block boundary is invalid in the list. |
| Supply `strong=[]` | All exchanges enter $V$. The onsite terms alone must select a unique ground state on each block. |

`strong`, `reference_exchanges` and `block_origins` require `blocks`. A matrix site or an
existing block must stay intact. For a raw matrix space, `h0` and `v`
determine its onsite split. To inspect the split before solving, use
`request()`.

```python
empty = glc.local_product(m, blocks=[[a, b]], strong=[], order=3)
vertex = empty.request()["model"]["sites"][0]
print(len(vertex["internal_bonds"]), len(vertex["weak_bonds"]))  # 0 1
```

For this zero-field example `empty.run()` raises a degenerate-vacuum
error. Four states have the same energy on a pair of free spins. Put an
appropriate internal exchange back into $H_0$ to select a singlet.

### When the covering has a larger period

Starting from a one-site repeat, make a two-site cell before choosing a
dimer covering. `glc.supercell` takes one positive integer per periodic
direction. Its second return value looks up an original site within the
new cell by its old translation. Use the new handles in subsequent calls.

```python
uniform = glc.model()
site = uniform.add_spin(0.5)
uniform.add_exchange(site, site, [1], 1)
doubled, image = glc.supercell(uniform, [2])
pair = [image(site, [0]), image(site, [1])]
covering = glc.local_product(doubled, blocks=[pair], order=2)
print(covering.run(threads=1).energy_per_cell.coefficients[0])  # -0.75
```

The physical exchanges remain uniform. $H_0$ contains the exchange
within each pair and $V$ the one joining consecutive pairs.

### Split the exchange on one bond

A spin-half dimer with isotropic exchange 1 and a Dzyaloshinskii–Moriya
coupling $D$ along $z$ has the physical exchange matrix
$J_{xy}=D$, $J_{yx}=-D$, $J_{xx}=J_{yy}=J_{zz}=1$. To expand about the
singlet of the isotropic dimer, put the identity matrix in $H_0$ and
the antisymmetric part in $V$.

```python
d = 0.25
exchange = [[1, d, 0], [-d, 1, 0], [0, 0, 1]]
isolated = glc.model()
u = isolated.add_spin(0.5)
v = isolated.add_spin(0.5, [0.5])
rung = isolated.add_exchange(u, v, [0], exchange)

split = glc.local_product(
    isolated, blocks=[[u, v]], reference_exchanges={rung: 1}, order=4,
)
split.add_observable("bond", glc.bond_energy(rung))
split.add_excitations()
split_result = split.run(threads=1)
print(split_result.energy_per_cell.coefficients)
print(split_result.expectation("bond", per="cell").coefficients)
```

The ground energy per dimer is
$E(\lambda)=-1/4-\sqrt{1+\lambda^2D^2}/2$. Its coefficients are
$(-3/4,0,-1/64,0,1/4096)$ through fourth order. The operator
`glc.bond_energy(rung)` measures the full exchange $J$ in the perturbed
state. Its expectation is $E(\lambda)+(1-\lambda)E'(\lambda)$, so its
linear coefficient is $-1/32$ even though the energy has no linear term.

Each key in `reference_exchanges` is a handle returned by
`m.add_exchange`. The value is a scalar for isotropic exchange or a
real $3\times3$ matrix $J_0$ oriented from the first spin to the second
in that call. The coupling along the expansion is
$J_0+\lambda(J-J_0)$. A zero reference leaves the full coupling in
$V$. Setting $J_0=J$ leaves the full coupling in $H_0$.

Only internal links of the chosen periodic covering qualify. If you
supply `strong`, include every key of `reference_exchanges` in it.
Unlisted links follow the table above. Use `split.describe()` to see
both matrices. The resulting reference must still have a unique local
ground state.

### A reusable block template

Use `glc.block()` if the same composite site recurs across models.
Its `add_spin` returns a constituent handle. `add_exchange` between
constituents defaults to `part="h0"` and also accepts `part="v"`.
You can supply one tensor per part on the same pair. The reference
uses the `"h0"` tensor, and the perturbation uses the `"v"` tensor
directly. The physical coupling is their sum in a common orientation.
After placing a block, index the placement to select a constituent.

```python
dimer = glc.block()
left = dimer.add_spin(0.5, position=[0])
right = dimer.add_spin(0.5, position=[0.5])
dimer.add_exchange(left, right, 1)

tiled = glc.model()
placed = tiled.add_site(dimer)
tiled.add_exchange(placed[right], placed[left], [1], 0.3)
equivalent = glc.local_product(tiled, order=3).run(threads=1)
print(equivalent.energy_per_cell.coefficients)
```

The template gives the strong-dimer row of the first table. Use the
physical spin model with `blocks` when you want to vary the covering or
use the original spin handles in measurements.

## Inspect the calculation and control its cost

```python
print(dimers.describe())
request = dimers.request()
events = []
run = dimers.run(threads=1, progress=lambda size, count: events.append((size, count)))
print(run["algorithm"], run["worker_threads"])
print(run.site_map()["sites"])
```

`describe()` formats the planned calculation. `request()` returns a copy
of the compiled request. Editing it leaves the calculation unchanged.
`glc.run(request)` solves that request directly. `dimers.run()` also
associates the original handles and the physical site map with the result.
The [saved map](getting-started.md#save-once-and-change-the-momentum)
is needed to recover the original indices after reloading grouped spins.

The optional progress callback receives the current size and count.
Their interpretation depends on the algorithm. Use `threads=1` for a
serial calculation. Larger worker counts require OpenMP and can increase
peak memory. Pass resource limits as a dictionary through `limits=`.
See [state and workspace limits](../python-interface.md#state-and-workspace-limits)
for shared and per-worker allowances.

### Algorithm and arithmetic choices

| Setting | Where it applies |
|---|---|
| `algorithm="clusters"` | Interaction clusters. The standard floating route for thermal, local-product and physical high-field calculations. Use it explicitly to cross-check an induced-site run. |
| `algorithm="sites"` | Induced sites. Automatic for numerical Ising energies, ordinary expectations and level-one hopping, and for high-field energy alone with independent reference fields. Inspect `result["algorithm"]` and the separate [static pass](response.md#ground-state-derivatives) when present. |
| `algorithm="abstract_graphs"` | [Reuse equivalent graphs](abstract-graphs.md) for quantum thermal or ground-state calculations. The thermal solver supports floating and selected rational inputs. |
| `algorithm="rectangles"` | Restricted spin-half Ising ground-state route with one site per cell, one or two dimensions, Cartesian nearest-neighbour diagonal bonds and onsite perturbations. No excitation sectors or combined symmetry reduction. |
| `internal_symmetry="auto"` | Check for conserved quantities that [protect a degenerate excitation](sectors.md#when-a-symmetry-protects-a-pair). Local products try commuting charges and then total spin. [Force `"su2"`](sectors.md#distinguishing-two-singlets-from-a-triplet), disable with `"off"` or supply generators. |
| `wave_storage="auto"` | Default for local-product calculations. Chooses dense or sparse wave storage. Force `"dense"` or `"sparse"` for comparisons. |
| `symmetry=True` | Request automatic lattice symmetry reduction with spglib. A [symmetry mapping](performance.md#check-the-symmetry-action) specifies more general actions. Local sector selection on blocks is a separate optimization. |
| `arithmetic="quad"` | Optional [binary128 solver](accuracy.md#quadruple-precision). Use with the standard series algorithms. Abstract graphs and NLCE have separate arithmetic choices. |
| `arithmetic="rational"` | Optional GMP build. [Classical thermal series](classical.md#read-thermodynamics-and-responses) accept rational embeddings and couplings. The default spin-half thermal solver and Ising `"sites"` accept at most one source. [Thermal abstract graphs](abstract-graphs.md#thermal-measurements) also allow multiple spin and moment sources and spatial responses. |

Check a different enumeration on the same reference without changing
its physical couplings.

```python
check = glc.high_field(m, order=3, reference_fields=fields, algorithm="clusters")
print(check.run(threads=1).energy_per_cell.coefficients)
```

This gives the independent-field row of the first table. For rational
arithmetic use exact couplings such as integers or `Fraction` in Python
mappings. Geometric coordinates and exactly representable spins such as
`0.5` remain valid. The following optional check uses exchange $1/2$ on a
uniform chain. The leading heat-capacity coefficient per spin is
$3J^2/16=3/64$.

```python
from fractions import Fraction

if glc.has_exact:
    exact_model = glc.model()
    u = exact_model.add_spin(0.5)
    exact_model.add_exchange(u, u, [1], Fraction(1, 2))
    exact = glc.high_temperature(exact_model, order=3, arithmetic="rational")
    coefficient = exact.run(threads=1).heat_capacity().coefficients[2]
    print(coefficient)                     # 3/64
```

See [when to request rational arithmetic](accuracy.md#when-to-request-rational-arithmetic)
and [how to budget memory for local states](performance.md#local-state-spaces-and-wave-storage). Continue to [choosing and measuring observables](observables.md)
or return to the [Python guide](../python-interface.md).
