# 3. Choosing and measuring observables

[Python guide](../python-interface.md) · [References](references.md) · [Response](response.md) · [Correlations](correlations.md)

Suppose you want the magnetization of a chain with two magnetic ions per
cell and unequal magnetic moments. The total spin, the magnetic moment and
the difference between the sublattice spins are three different operators.
You can measure all three in one floating-point high-temperature
calculation, then combine their series without solving any more clusters.

This chapter starts with a lookup table. The [chain example](#spin-and-magnetic-moment)
shows how the normalization works. Continue with [response functions](response.md)
to calculate derivatives with respect to a source, or [equal-time
correlations](correlations.md) for real space, momentum space, correlation
lengths and integrated neutron weights. Each page runs independently,
from top to bottom.

## Find a measurement

Let `calc` be a [calculation](references.md#which-constructor-fits-the-model)
and `r = calc.run()` its result. The `add_` methods change the calculation
and return `None`. Attach all desired measurements before running. For a
saved series calculation, start with `print(r.describe())` and `r.series_names`.
For NLCE, use `.at_order(n)` on the selected quantity to read a partial sum.

| Physical quantity | Before running | Read from the result |
|---|---|---|
| Energy per spin or per cell | Automatic | `r.energy` or `r.energy_per_cell` |
| Thermal $\ln Z$, entropy, heat capacity | `glc.high_temperature` for a series or [thermal NLCE](nlce.md#a-first-calculation) for a grid | `r.log_partition()`, `r.entropy()`, `r.heat_capacity()` |
| Thermal mean only | `calc.add_expectation(name, op)` | `r.expectation(name)` |
| Magnetization, bond order, local expectation | `calc.add_observable(name, op)` | `r.expectation(name)` |
| [Thermal frequency moments](frequency-moments.md#thermal-series) | `calc.add_frequency_moments(probes, powers=[k])` | `r.frequency_moment(name, k, momentum=q)` |
| [Quantum Fisher information](thermal-qfi.md) | `calc.add_quantum_fisher_information(probes)` | `r.qfi(name, momentum=q)` |
| [Infinite-temperature frequency moments](frequency-moments.md) | `glc.frequency_moments(m, order=n)` and `calc.add_observable(mapping)` | `r.frequency_correlation(a, b, delta)`, `r.frequency_moments(a, b, momentum=q)` |
| [Thermal NLCE time trace](nlce.md#equilibrium-time-correlations) | `calc.add_time_correlations(probes, times=times, pairs=[("a", "b")])` | `r.time_correlation("a", "b").at_order(n)` |
| [Quench or diagonal ensemble](nlce-states.md) | `calc.add_expectation(name, op)` on `glc.quench_nlce` or `glc.diagonal_ensemble_nlce` | `r.expectation(name).at_order(n)` |
| [Numerical ground-state entanglement](nlce-states.md#ground-state-cuts) | `r = glc.renyi_entropy(ground, planes=cuts, indices=[1, 2])` | `r.entropy(index=1).at_order(n)` |
| [Thermal logarithmic negativity](nlce-states.md#thermal-logarithmic-negativity) | `r = glc.log_negativity(thermal, planes=cuts)` | `r.at_order(n)` |
| [Thermal mutual information](renyi.md#thermal-mutual-information) | `r = glc.experimental.renyi_mutual_information(calc, planes=cuts)` | `r.series(2)` |
| [Experimental Rényi series](renyi.md) | `r = glc.experimental.renyi_entropy(calc, planes=cuts, indices=[2, 6])` | `r.series(2)` |
| [Experimental ground-state frequency moments](ground-moments.md) | `r = glc.experimental.frequency_moments(calc, mapping, powers=[4])` | `r.frequency_moment(a, 4, momentum=q)`, `r.frequency_moment_at(a, 4, delta=d)` |
| [Thermal susceptibility](response.md#one-spin-in-a-field) | `calc.add_observable(mapping)` | `r.susceptibility(a, b)` or `r.susceptibility_tensor()` |
| [Higher field derivatives](response.md#higher-field-derivatives) | `glc.high_temperature(m, order=n, field_order=k)` and one `calc.add_observable(name, op)` | `r.field_derivative(name, k)` |
| [High-temperature susceptibility at arbitrary momentum](response.md#static-susceptibility-at-any-momentum) | Register the sources, then `calc.add_susceptibility(a, b, spatial=True)` | `r.susceptibility(a, b, momentum=q)` |
| [Ground-state susceptibility](response.md#ground-state-derivatives) | `calc.add_static_response(op)` | `r.static_response().susceptibility` |
| Energy derivatives or twist stiffness | `calc.add_static_response(op, kind=..., contact=...)` | Read `energy_derivative`, `energy_second_derivative` or `stiffness` on `r.static_response()` |
| [Variance and ordered covariance](response.md#ordered-products) of all named thermal sources | `calc.add_covariances()` | `r.variance(a)`, `r.covariance(a, b)` or `r.covariance_tensor()` |
| [Connected structure factor](correlations.md#basis-phases) of explicit probes | `calc.add_static_structure_factor(probes)` | `r.variance(a, momentum=q)` or `r.covariance(a, b, momentum=q)` |
| [Real-space correlations](correlations.md#real-space-pairs) | Either equal-time request above | `r.correlation(a, b, delta)`, `r.connected_correlation(a, b, delta)`, `r.connected_correlations(a, b)` or `r.physical_correlation(name, i, j, delta)` |
| [Second-moment length](correlations.md#second-moment-length) | Either equal-time request | `r.correlation_length_squared(a, momentum=q)` or `r.correlation_length(a, momentum=q, at=x)` |
| [One-particle dispersion](excitations.md#formal-series-or-evaluated-energies) | `calc.add_excitations()` | `r.hopping`, `r.band_series(q)`, `r.branches(q)` or `r.spectrum([q])` |
| [Dynamical structure factor](excitations.md#dynamical-structure-factor) | `calc.add_dynamical_structure_factor(probes)` with the desired sector | `r.spectrum([q])` for one particle, `r.pair_weight_series([q])` or `r.pair_spectrum([q], cutoff=...)` for two |
| [Interacting pairs](pairs.md) | `calc.add_two_particle()` | `r.two_particle`, `r.pair_bound_series([q])` or `r.pair_spectrum([q], cutoff=...)` |
| [Isolated pair family](pairs.md#select-one-family-directly) | `calc.add_isolated_pair(bare_energy=e, momenta=[q])` | `r.isolated_pair_series()` for poles and family weights |
| [Magnetic neutron weights](correlations.md#integrated-neutron-weight) | Cartesian static or dynamical probes | `r.neutron_intensity(q)` for integrated weight or `r.neutron_spectrum([q])` for resolved intensities |

Here `q` is one momentum in reciprocal lattice units. `[q]` is a list of
momenta. `delta` translates the **second** endpoint in integer cells.
Names in `r.observable_names` refer to source operators. Equal-time and
dynamical probes have their own names. Reusing a name across these families
is allowed. Request each family whose data you need.

For a single ordered moment, an expectation suffices. A susceptibility
needs the response of the state to a source. A structure factor needs
products at different positions, and a resolved spectrum also needs
transition amplitudes and excitation energies. If you only need a gap,
request `add_excitations()` alone. See [cost of reading a result](correlations.md#cost-of-reading-a-result)
before adding probes or evaluating a new spectrum.

## Which expansions support it?

For [numerical cluster sums](nlce.md#measurements), `glc.nlce` supports
energy, means, connected correlations and static susceptibility for
quantum models. Thermal runs also give entropy and heat capacity.
NLCE susceptibility is a uniform source derivative. The [equal-time covariance](nlce.md#measurements)
can also be evaluated at nonzero momentum. To compute the **static response**
at a chosen momentum, use [a high-temperature series](response.md#static-susceptibility-at-any-momentum).
At zero temperature, NLCE automatically uses dense diagonalization for
static susceptibility. Setting `solver="xdiag"` rules out this measurement.

For [strong coupling at fixed temperature](strong-coupling.md), use
`r.energy()` or `r.susceptibility(name)` and select a temperature with
`.series(index=i)`. Strong-coupling grids default to **per cell**.
Equilibrium NLCE gives **per spin** by default.

For [classical spins](classical.md#read-thermodynamics-and-responses), use
`glc.high_temperature` with spin, moment, onsite polynomial or bond probes.
Floating calculations support multiple sources and spatial covariances.
Rational calculations support one source. The table below covers quantum models.

The [infinite-temperature frequency moments](frequency-moments.md) use
a separate calculation for spin, matrix and grouped sites.
The [experimental ground-state moments](ground-moments.md) take a floating
Ising, high-field or local-product calculation without other measurements.
The table covers the general floating expansion routes. Use interaction clusters for the
broadest choice of zero-temperature measurements. Restrictions below
depend on the reference, the operators and the algorithm.

| Measurement | High temperature | Ising | High field | Local product |
|---|---|---|---|---|
| Energy | Yes | Yes | Yes | Yes |
| Named expectations | Multiple | One | One | One |
| Static susceptibility | Named sources | Energy derivative | Energy derivative | Energy derivative |
| Equal-time probes | Onsite and bond | Onsite | Onsite | Onsite on a reference block |
| Excitations with optional weights | No | Yes | Yes | Yes |
| Interacting pairs | No | Yes | Yes | Two distinct blocks |
| Direct isolated family | No | Yes | Yes | No |
| [Experimental Rényi entropy](renyi.md) | No | Yes | Yes | Whole sites or blocks |

- A bond joining two reference blocks can be used for an expectation or
  an energy derivative. The zero-temperature equal-time solver requires
  onsite components. A product internal to one block can be represented
  by an onsite matrix on that block. Thermal covariances also support
  operators spanning links.
- The Ising `"sites"` algorithm admits one onsite equal-time channel.
  For a static derivative its linear insertion may change at most one
  endpoint of a bond. Choose `"clusters"` for multiple ordered channels,
  a spatially modulated derivative, general bond derivatives and pair
  calculations. [Auxiliary fields](references.md#ising-axes-and-a-longitudinal-shift)
  allow energy, [one expectation](#transverse-observables-with-an-auxiliary-field)
  and ordinary one-particle excitations.
- [Rational arithmetic](accuracy.md#when-to-request-rational-arithmetic)
  supports spin-half thermal and Ising series with one source, including
  Ising one-particle energies. Use [thermal abstract graphs](abstract-graphs.md#exact-spatial-rows-and-frequency-moments)
  for exact spatial correlations, static responses and frequency moments
  of compatible quantum spin models. Ground-state derivatives, dynamical
  intensities and interacting pairs require floating arithmetic.
- Sector separation matters. A ground-state calculation can succeed even
  when the requested excitations mix with states outside the retained
  space. An isolated pair needs its own separation check. It does not
  supply a scattering continuum.

## Normalization and known order

Let $N_c$ be the number of translation cells, $s$ the number of physical
spins in one cell and $N_s=sN_c$. For an extensive operator $A$, its
expectation per site is $\langle A\rangle/N_s$ and its expectation
per cell is $\langle A\rangle/N_c$. The divisor counts **all** spins,
including sites with zero probe weight. Grouping spins into blocks does
not change it. A matrix model without a physical spin count requires
`per="cell"` or `energy_per_cell`.

For a thermal expansion of order $n$, let $L=\ln Z/N_s$. Replace $N_s$
by $N_c$ for a cell result.

| Quantity | Series per spin | Highest power |
|---|---|---|
| `r.log_partition()` | $L$ | $\beta^n$ |
| `r.energy` | $-\partial_\beta L$ | $\beta^{n-1}$ |
| `r.entropy()` | $S/(N_sk_B)=L-\beta\partial_\beta L$ | $\beta^n$ |
| `r.heat_capacity()` | $C/(N_sk_B)=\beta^2\partial_\beta^2 L$ | $\beta^n$ |
| `r.expectation(name)` and `r.susceptibility(name)` | Source derivatives at zero source | $\beta^{n-1}$ |
| `r.field_derivative(name, k)` | $\partial_s^k L$ at zero extra source | $\beta^n$ |
| Equal-time covariance | Ordered connected product | $\beta^n$ |

At zero temperature the energy, ordinary expectations, static derivatives
and equal-time series are in $\lambda$ through order $n$. Derived series
can have a different order. Read `series.variable`, `series.order`,
`series.normalization` and `series.coefficients`. For exact entropy and
$\ln Z$, retain `ExactSeries.log_offset` or use `to_numeric()` to include
the logarithmic constant.

## Spin and magnetic moment

Take a spin-half chain with two sites per cell. The strong bond has
$J=2$, the weak bond $J'=0.25$ and the applied field is $B_z=1$.
Set $\mu_B=0.5$, $g_a=2$ and $g_b=3$. The Zeeman part of the physical
Hamiltonian in each cell is then $-S_a^z-1.5S_b^z$.

```python
import glc

z = [0, 0, 1]
cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([0.5])
m = glc.model(cell, spin=0.5, field=[0, 0, 1], mu_b=0.5)
m.set_g(a, 2)
m.set_g(b, 3)
link = cell.bond(a, b, [0])
strong = m.add_exchange(link, 2)
m.add_exchange(b, a, [1], 0.25)
```

A direction $\mathbf d$ and real weights $w_i$ define the two projections

$$
Q_{\rm spin}=\sum_i w_i\,\mathbf d\cdot\mathbf S_i,
\qquad
Q_{\rm moment}=\mu_B\sum_i w_i\,(g_i^{\mathsf T}\mathbf d)\cdot\mathbf S_i.
$$

GLC uses the supplied direction without normalizing it. Its length
therefore multiplies an expectation once and a diagonal susceptibility
twice. A moment already includes the local magnetic factors. The spin
projection is independent of $g$. Neither operator changes the reference.

```text
glc.spin(direction, *, weights=None, site=None)
glc.moment(direction, *, weights=None, site=None)
glc.cartesian_spins(*, weights=None, prefix='S', site=None)
glc.cartesian_moments(*, weights=None, prefix='M', site=None)
glc.onsite(matrices)
```

In three dimensions `"x"`, `"y"` and `"z"` denote the Cartesian unit
vectors. Use `site=` to select a physical spin in each translation cell.
With the two sites above, `glc.spin("z", site=a)` gives the same request as
`glc.spin("z", weights=[1, 0])`. For a placed block use a constituent
such as `site=rung[left]`. Choose either `site` or `weights`. The per-spin
normalization still counts all physical spins in the cell.

```python
local_z = glc.spin("z", site=a)
pauli_z = glc.spin([0, 0, 2], site=a)
staggered_moment = glc.moment("z", weights=[1, -1])
```

The first two calls in the signature list make one operator. The Cartesian helpers return a
mapping of three operators, named `Sx`, `Sy`, `Sz` or `Mx`, `My`, `Mz`
by default. Weights default to one. Give one scalar per spin in basis
order or a mapping covering the physical handles. For different axes on
different sites, use `glc.onsite`. Supply one operator per original
vertex, in site order or keyed by handle. Each entry can be a Hermitian
matrix or, for a physical spin, a [spin polynomial](hamiltonians.md#build-onsite-spin-polynomials).
For example, after `sx, sy, sz = glc.spin_components()`, the probe
`glc.onsite({a: sz, b: sx})` measures $S_a^z+S_b^x$. The following example
writes the same probe using explicit spin-half matrices.

```python
sz = [[0.5, 0], [0, -0.5]]
sx = [[0, 0.5], [0.5, 0]]
calc = glc.high_temperature(m, order=4)
calc.add_observable({
    "spin": glc.spin(z),
    "moment": glc.moment(z),
    "odd": glc.spin(z, weights={a: 1, b: -1}),
    "tilted": glc.onsite({a: sz, b: sx}),
    "bond": glc.bond_operator(link, 1),
    "exchange": glc.bond_energy(strong),
})
r = calc.run(threads=1)
print(r.observable_names)
for name in r.observable_names:
    print(name, r.expectation(name).coefficients[1])
```

| Name | Coefficient of $\beta$ per spin |
|---|---:|
| `spin` | 0.3125 |
| `moment` | 0.40625 |
| `odd` | −0.0625 |
| `tilted` | 0.125 |
| `bond` | −0.1875 |
| `exchange` | −0.375 |

For a spin half with Zeeman term $-h S^z$, the high-temperature expansion
starts at $\langle S^z\rangle=\beta h/4+O(\beta^2)$. Thus the spin
coefficient is $(1+1.5)/8$ and the moment coefficient is
$(1^2+1.5^2)/8$. The transverse spin on $b$
contributes zero to first order. Only $a$ contributes to `tilted`, but
the per-spin divisor remains two.

### Source names and combinations

Use `calc.add_observable(name, op)` for one source or
`calc.add_observable(mapping)` for a collection. Names must be unique
nonempty strings. A mapping is validated as a whole before the calculation
changes. A one-entry mapping works on single-source routes.

```text
r.expectation(name, *, per='site')
r.susceptibility(first, second=None, *, momentum=None, per='site')
r.susceptibility_tensor(names=None, *, momentum=None, per='site')
```

Named expectations and thermal responses accept **real** linear
combinations of complete source channels. To isolate spin $a$ from the
uniform and odd channels use $(Q_{\rm spin}+Q_{\rm odd})/2$.

```python
only_a = {"spin": 0.5, "odd": 0.5}
print(r.expectation(only_a, per="cell").coefficients[1])  # 0.25
print(r.susceptibility(only_a).coefficients[1])          # 0.125
print(r.susceptibility("spin", "moment").coefficients[1])  # 0.3125
tensor = r.susceptibility_tensor(["spin", "odd"])
```

Omitting `second` uses the first operator on both sides of the response.
The tensor is a tuple of rows of series, in the requested order or in
source order when `names` is omitted. These contractions reuse the saved
coefficients. Exact contractions accept integers, fractions, finite
`Decimal` values and rational strings. Use `Fraction(1, 2)` in place
of `0.5` for a rational weight.

## Bond order and exchange energy

```text
glc.bond_energy(terms)
glc.bond_operator(bonds, tensor=None, *, tensors=None)
```

`bond_energy` takes one exchange handle returned by `add_exchange`
or an iterable of handles. It includes each physical coupling.
`bond_operator` takes geometry handles and uses the supplied scalar
times the identity or real $3\times3$ tensor. Use one shared `tensor`
or an ordered `tensors` sequence with exactly one tensor per bond.
The exchange must exist on the selected link. If stored in reverse,
GLC transposes the supplied tensor into the stored orientation.

For the example above, `exchange` measures $2\mathbf S_a\cdot\mathbf S_b$
and `bond` measures $\mathbf S_a\cdot\mathbf S_b$. Thus the expectation
doubles and its diagonal susceptibility quadruples.

A longitudinal dimer order parameter measures the difference
$D=\sum_R(S^z_{Ra}S^z_{Rb}-S^z_{Rb}S^z_{R+1,a})$. At zero temperature
put the strong exchange and physical onsite terms in $H_0$ and the
weak exchange in $\lambda V$.

```python
zz = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
minus_zz = [[0, 0, 0], [0, 0, 0], [0, 0, -1]]
d = glc.bond_operator([link, cell.bond(b, a, [1])], tensors=[zz, minus_zz])
cold = glc.local_product(m, blocks=[[a, b]], order=3)
cold.add_observable("dimer", d)
ordered = cold.run(threads=1)
print(ordered.expectation("dimer", per="cell").coefficients)
```

The unequal local fields mix the singlet and the zero-component triplet.
At $\lambda=0$ the two dimer spins have opposite mean polarizations of
magnitude $1/(2\sqrt{17})$. The strong link contributes $-1/4$ and the
intercell product factorizes to $-1/68$. The constant coefficient of
the difference per cell is therefore $-1/4+1/68=-4/17$.

## Ordered moment in an Ising expansion

Reuse the same geometry with unit exchange on both links and zero field.
In the chosen Néel state, $H_0$ contains the longitudinal exchange and
$V$ the transverse exchange. The reference axes select the state.
The weights in the measurement independently select the staggered moment.

```python
antiferromagnet = glc.model(cell, spin=0.5)
antiferromagnet.add_exchange(glc.neighbours(cell), 1)
neel = glc.ising(antiferromagnet, axes={a: z, b: [0, 0, -1]},
                 algorithm="sites", order=4)
neel.add_observable("ms", glc.spin(z, weights={a: 1, b: -1}))
neel.add_static_structure_factor({"z": glc.spin(z)})
af = neel.run(threads=1)
print(af.expectation("ms").coefficients)
print(af.physical_correlation("z", a, b))
print(af.physical_correlation("z", a, b, connected=True))
```

The moment per spin starts at $1/2$. Flipping an antiparallel pair
costs 1 with matrix element $1/2$. Each spin belongs to two links, so
its probability to be reversed starts at $2(\lambda/2)^2$. The moment
series through fourth order is $1/2-\lambda^2/2-\lambda^4/8$.
This low-order series describes the chosen branch near the Ising
limit. Its sum at $\lambda=1$ does not establish the physical order.

The first pair query starts at $-1/4$. The connected query starts at
zero because the product of the two means already accounts for that
constant. See [real-space pairs](correlations.md#real-space-pairs) for
the subtraction at higher orders.

### Staggered magnetization with an auxiliary field

Keep the same physical chain and measure the same staggered operator.
An [auxiliary field](references.md#ising-axes-and-a-longitudinal-shift)
$t=0.5$ along each local axis raises the reference cost of a pair flip
from $1$ to $1+2t=2$. Its contribution to the Hamiltonian cancels at
$\lambda=1$.

```python
shifted_neel = glc.ising(
    antiferromagnet, axes={a: z, b: [0, 0, -1]},
    order=4, algorithm="sites", auxiliary_field=0.5,
)
shifted_neel.add_observable("ms", glc.spin(z, weights={a: 1, b: -1}))
shifted_af = shifted_neel.run(threads=1)
print(shifted_af.expectation("ms").coefficients)
```

The result per spin is
$$
m_s(\lambda)=\tfrac12-\tfrac18\lambda^2-\tfrac18\lambda^3
             -\tfrac{53}{1152}\lambda^4+O(\lambda^5).
$$
The doubled pair cost reduces the second-order correction by a factor
of four. The diagonal counterterm in $V$ produces a cubic correction.
The shifted and unshifted partial sums can differ at $\lambda=1$.

GLC computes the normalized expectation directly. For an independent
check, add a **physical** staggered term $-bQ$ with
$Q=\sum_R(S^z_{R,a}-S^z_{R,b})$. At fixed $t$ the moment is
$-\partial e/\partial b$ at $b=0$, where $e$ is the energy per spin.
Varying $t$ instead gives $-\partial e/\partial t=(1-\lambda)m_s$.

### Transverse observables with an auxiliary field

Use the same `add_observable` method for any supported spin, magnetic
moment, onsite matrix or bond expectation. For example, the transverse
part of the exchange on the same chain is
$Q=\sum_{\langle ij\rangle}(S_i^x S_j^x+S_i^y S_j^y)$.

```python
xy = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
transverse = glc.ising(
    antiferromagnet, axes={a: z, b: [0, 0, -1]},
    order=3, auxiliary_field=0.5,
)
transverse.add_observable("xy", glc.bond_operator(glc.neighbours(cell), xy))
xy_result = transverse.run(threads=1)
print(xy_result.expectation("xy").coefficients)
```

The result per spin is $-\lambda/4-\lambda^2/8+\lambda^3/96$ through
third order. If the physical Hamiltonian contains $J_{xy}Q$, the
transverse term enters $\lambda V$. At fixed auxiliary field,
$\partial e/\partial J_{xy}=\lambda\langle Q\rangle/N$ for $N$ spins.
The first-order expectation therefore checks the second-order energy
derivative with respect to $J_{xy}$.

GLC tests the observable in each local Ising basis, including the
site-dependent $g$ tensors for `glc.moment`. A diagonal insertion can
use the compact state search. An off-diagonal insertion can close a
path on one additional site, so the calculation uses the full product
basis on each retained cluster. Check `xy_result["compact_states"]` to
see which basis the ground-state measurement used. Leave
`require_site_certificate` off for off-diagonal insertions. A nonzero
shift still supports just one expectation per calculation.

## Diagonal expectations at large spin

Choose `algorithm="sites"` to compute a longitudinal expectation directly.
For bilinear Ising expansions, a diagonal measurement preserves the
finite-order level bound.
For example, this chain needs only four levels per site through order six.

```python
import glc

m = glc.model(field=[0, 0, .5])
large_spin = m.add_spin(100)
m.add_exchange(large_spin, large_spin, [1], [[.3, 0, .1], [0, .2, 0], [.1, 0, -1]])
calc = glc.ising(m, axes=[[0, 0, 1]], order=6, algorithm="sites")
calc.add_observable("ordered", glc.spin("z"))
result = calc.run(threads=1)
assert result["site_level_bound"]["max_indexed_level"] == 3
ordered_coefficients = result.expectation("ordered").coefficients
```

The spin still has $S=100$ in the matrix elements and the stability check.
GLC tests each measured direction in its own local frame, including the
weights and magnetic tensors. A bond tensor must be longitudinal on both
ends. Explicit diagonal matrices require signed $z$ axes on the sites
they act on. A general onsite term in the Hamiltonian can jump several
levels and disables this reduction.

Frustrating longitudinal bonds and opposing fields are allowed. GLC
checks full spin reversals
on the support using the physical spins and all incident bonds. A positive
`result.get("ising_corner_clusters", 0)` counts finite
kernels where this test avoided a full diagonal scan.

When the proof succeeds and saves space, the result includes
`site_level_bound`. To require it, pass
`limits=dict(site_level_bound=True, require_site_certificate=True)`.
To compare with the full index at small spin, pass
`limits=dict(site_level_bound=False)`. Automatic mode can fall back to
that index subject to the workspace limit and the full-matrix spin cap
of 50. A forced request fails if the proof is unavailable.
At large spin, check for cancellation by comparing successive orders
and repeat with `arithmetic="quad"` where available. Reducing the level
index does not increase numerical precision.

## Operators on general local spaces

In the basis $(|0\rangle, |1\rangle)$ take $H_0=2\sum_R n_R$ and
$V=0.25\sum_R X_RX_{R+1}$, with $n=|1\rangle\langle1|$ and
$X=|0\rangle\langle1|+|1\rangle\langle0|$. No spin count is assigned.

```text
glc.operator(site, name, coefficient=1)
glc.product(bond, left, right, coefficient=1)
glc.components(terms)
```

These constructors use the local backend. Supply real probe coefficients.
`operator` selects a named matrix on one site. `product` uses named
matrices on the two endpoints of an oriented bond. `components` sums
the terms into one observable. Use Hermitian measurements. Keep
separate channels if you need their individual responses later.

```python
raw = glc.model()
site = raw.add_local([[0, 0], [0, 2]], {
    "n": [[0, 0], [0, 1]],
    "x": [[0, 1], [1, 0]],
})
edge = raw.cell.bond(site, site, [1])
raw.add_product(edge, "x", "x", 0.25)
density = glc.operator(site, "n")
physical = glc.components([
    glc.operator(site, "n", 2),
    glc.product(edge, "x", "x", 0.25),
])

trace = glc.high_temperature(raw, order=4)
trace.add_observable({"n": density, "h": physical})
trace.add_covariances()
hot = trace.run(threads=1)
print(hot.expectation("n", per="cell").coefficients[0])  # 0.5
print(hot.energy_per_cell.coefficients)
print(hot.expectation("h", per="cell").coefficients)
print(hot.variance("h", per="cell").coefficients[:3])
```

The two energy series agree. At infinite temperature $\mathrm{Var}(2n)=1$
and the interaction contributes $0.25^2$ per link. This gives a variance
of 1.0625 per cell and the same coefficient of $\beta^2$ in the heat
capacity. Here the probe is the Hamiltonian itself, so the identity
$C/k_B=\beta^2\mathrm{Var}(H)$ holds.

### A fixed operator in a changing Hamiltonian

```python
local = glc.local_product(raw, order=4)
local.add_observable("h", physical)
vacuum = local.run(threads=1)
print(vacuum.energy_per_cell.coefficients[:3])                # (0, 0, -0.015625)
print(vacuum.expectation("h", per="cell").coefficients[:3])   # (0, -0.03125, 0.015625)
```

The energy belongs to $H_0+\lambda V$. The fixed probe measures
$H_0+V$ in the state at $\lambda$. By the Hellmann–Feynman relation,

$$
\langle H_0+V\rangle_\lambda
= E(\lambda)+(1-\lambda)E'(\lambda).
$$

A pair flip costs 4, so $E_2=-(0.25)^2/4$ per cell. The probe has
linear coefficient $2E_2$. Compare the identity only through the
common known order after differentiating. This difference also matters
when measuring a weak bond using `bond_energy`.

Next, [calculate static response and ordered fluctuations](response.md).
