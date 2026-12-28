# Equal-time correlations, length scales and spectral weight

[Observables](observables.md) · [Response functions](response.md) · [Python guide](../python-interface.md)

For an antiferromagnetic dimer, a uniform spin probe has zero weight in
the singlet. With opposite phases on the two sites, the same spin
components excite a triplet. We will see how this distinction enters a
Fourier transform, then check how much of the equal-time weight is
recovered by one- and two-particle excitations.

Use the alternating spin-half chain with sites at 0 and $1/2$, cell
length 1, zero field and exchanges 1 and 0.2. The thermal calculation
retains all three Cartesian spin components through $\beta^5$.

```python
import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([0.5])
m = glc.model(cell, spin=0.5)
m.add_exchange(a, b, [0], 1)
m.add_exchange(b, a, [1], 0.2)

calc = glc.high_temperature(m, order=5)
calc.add_static_structure_factor(glc.cartesian_spins(), momenta=[[0], [1]])
r = calc.run(threads=1)
print(r["static_structure"]["channels"])     # Sx, Sy, Sz
print(r["static_structure"]["components"][:2])
```

Use `r.static_structure_factor("Sz", momentum=[0.37])` for the connected
equal-time series at another momentum. For a comparison with the
imaginary-time integral of the same operator, see
[static susceptibility at any momentum](response.md#static-susceptibility-at-any-momentum).

A **channel** is a named operator. Each channel can have several
**components** at different positions. Here `Sx` contributes the first
two components, one on each spin. Component numbers refer to the saved
list. Channel numbers refer to `channels`.

## Real-space pairs

```text
r.correlation(a, b, delta=(0,), *, connected=False)
r.connected_correlation(a, b, delta=(0,))
r.connected_correlations(a, b)
r.physical_correlation(channel, a, b, delta=(0,), *, connected=False)
```

Select a channel by name, a spin or moment on one site by `(name, site)`,
or a compiled component by its integer index. A mapping of selectors to
complex weights makes a linear combination. A site selector retains the
original probe weight. A handle such as `a` belongs to the live model.
After reloading, use the original zero-based site index, keeping the
[grouping companion file](getting-started.md#save-once-and-change-the-momentum)
when applicable.

```python
az, bz = ("Sz", a), ("Sz", b)
within = r.physical_correlation("Sz", a, b)
between = r.connected_correlation(bz, az, [1])
table = r.connected_correlations(az, bz)
print(within[:2])                    # (0j, -0.0625+0j)
print(between[:2])                   # (0j, -0.0125+0j)
print(table[(0, 0, 0)][:2])
```

`delta` is an integer translation in **cells** of the second component.
Thus `within` measures the strong link and `between` joins $b_R$ to
$a_{R+1}$. The coefficients are complex tuples with no division by
the spin count. Spin inversion gives zero mean spin here. The full
and connected correlations coincide and start at $-\beta J/16$ on
each link.

In general the full product and its connected part differ,

$$
\langle A_0^\dagger B_R\rangle =
C_{AB}(R)+\langle A_0\rangle^*\langle B_R\rangle.
$$

The product on the right is a convolution of series coefficients.
`connected_correlations` is a sparse dictionary keyed by three-integer
translation tuples. A missing entry has zero **connected** coefficients
through the computed order. For a concrete example, take independent
spin halves in a field $H=-2\sum_i S_i^z$.

```python
free = glc.model(field=[0, 0, 2])
free.add_spin(0.5)
independent = glc.high_temperature(free, order=4)
independent.add_static_structure_factor({"z": glc.spin("z")})
single = independent.run(threads=1)
far = single.correlation("z", "z", [10])
far_connected = single.connected_correlation("z", "z", [10])
print(far[2], far_connected[2])     # 0.25+0j, 0j
```

At any nonzero separation the full product is
$\tfrac14\tanh^2\beta$. The connected part vanishes at every order.

Use `glc.ComplexSeries` when you want the order, real and imaginary
parts or polynomial evaluation of a pair. Keep its physical normalization.

```python
pair = glc.ComplexSeries(within, variable="beta", normalization="one spin pair")
print(pair.order, pair.real.coefficients[1])  # 5, -0.0625
```

### Preselecting pairs

Both `add_static_structure_factor` and `add_covariances` accept a list
such as `pairs=[dict(a=0, b=1, delta=[0])]`. The indices select **components**.
In the chain calculation above they mean the two $S^x$ components in
one cell. Inspect the component list before reusing indices for another
probe selection. The [single-spin response example](response.md#one-spin-in-a-field)
instead has one site and three components, so the same pair means $S^x S^y$.

The output `r["static_structure"]["correlations"]` stores the requested
full pairs in order, with `known_order` and `[real, imaginary]` coefficient
pairs. The native solver constructs these before serialization. You can
still query other separations from the saved means and connected rows.
The `pairs` argument selects extra output and does not limit the expansion
to those separations.

## Basis phases

For channels with components at positions $r_i$ in fractional cell
coordinates, GLC uses

$$
A(q)=\sum_{R,i}e^{2\pi i q\cdot(R+r_i)}A_i(R),\qquad
C_{AB}(q)=\frac{\langle A(q)^\dagger B(q)\rangle_c}{N_s}.
$$

This gives a positive Fourier phase for the displacement of the second
operator relative to the first. Use `per="cell"` to divide by the number
of cells instead. Momentum is in reciprocal lattice units. Spin positions,
bond midpoints and local operator offsets enter the phase individually.

```python
staggered = {az: 1, bz: -1}
uniform = r.variance("Sz", momentum=[0])
peak = r.variance("Sz", momentum=[1])
odd = r.variance(staggered, momentum=[0])
print(uniform.coefficients[:2])     # (0.25, -0.075)
print(peak.coefficients[:2])        # (0.25,  0.075)
print(odd.coefficients[:2])         # (0.25,  0.075)
mixed = r.covariance(az, bz, momentum=[0.25], per="cell")
```

The phases of whole cells are the same at $q=0$ and $q=1$, but the phase
of $b$ changes sign. Consequently `peak` and `odd` agree at every known
order. Reducing all momenta modulo 1 would lose the basis interference.

The default `momentum=(0,)` sums over all translations. It differs
from the single cell pair at `delta=[0]`. A whole-channel real-space
query combines components in a cell without Fourier phases. For a
general momentum use `covariance` directly. GLC can evaluate `mixed`
at $q=1/4$ even though only 0 and 1 were requested initially.

## Second-moment length

```text
r.correlation_length_squared(name, *, momentum=(0,), direction=None)
r.correlation_length(name, *, at, momentum=(0,), direction=None, order=None)
```

Choose a maximum of the connected structure factor $S(Q)$ for your
operator. Supply the momentum in reciprocal lattice units. Internally
the derivative is with respect to physical wave number along a unit
Cartesian vector $\hat e$,

$$
\xi_{\hat e}^2(Q) =
-\frac{\left.\partial_k^2 S(Q+k\hat e)\right|_{k=0}}{2 S(Q)}.
$$

GLC multiplies each real-space coefficient by $(\hat e\cdot r)^2$,
including the basis displacement. There is no momentum step to choose.
`direction` is normalized internally. Omit it to average the curvature
over an orthonormal basis of the periodic subspace.

```python
xi2 = r.correlation_length_squared("Sz", momentum=[1], direction=[1, 0, 0])
xi = r.correlation_length("Sz", momentum=[1], at=0.3)
print(xi2.coefficients[:3])         # (0, 0.0375, 0.009375)
print(xi)                           # approximately 0.1096863 cell lengths
```

At first order the two bonds have physical length $1/2$. The coefficient
of the curvature numerator is therefore $0.075/4$. Dividing by
$2S(1)=2(1/4)$ at infinite temperature gives $0.0375$ for the linear
coefficient of $\xi^2$.

`correlation_length_squared` returns a `Series` in squared length units.
The length itself can start as $\sqrt{\beta}$. `correlation_length`
evaluates the truncated squared series and takes its square root.
The result above uses all five orders. Specify `order=` to test the
effect of truncation.

Before division GLC checks the curvature and $S(Q)$ separately at each
order. It treats a sum as zero for this ratio if its magnitude is at most
$10^{-13}$ times the sum of the magnitudes of its weighted real-space
terms. This relative test keeps small coefficients that are well resolved,
even when the couplings are small. It also applies at momenta requested
in the calculation. The saved data and the values returned by
`static_structure_factor` are unchanged.

Shared leading zeros cancel, which can lower the known order. If $S(Q)$
vanishes through the last available order or the curvature starts before
$S(Q)$, both length methods raise `ValueError`. This can occur for a
conserved total spin at zero momentum. If the evaluated square is negative,
check the peak and the truncation before interpreting a length.

## Integrated neutron weight

Compare the equal-time weight with the contribution of selected
excitation sectors at zero temperature. Keep the same chain with
$g=I$ and $\mu_B=1$. Put the unit exchanges in $H_0$ and the 0.2
intercell exchanges in $V$. The three Cartesian moments are measured
separately in the equal-time and dynamical calculations.

```python
moments = glc.cartesian_moments()
cold = glc.local_product(m, order=3, blocks=[[a, b]])
cold.add_static_structure_factor(moments)
cold.add_two_particle()
cold.add_dynamical_structure_factor(moments)
ground = cold.run(threads=1)

q = [1]
total = ground.neutron_intensity(q)
one = ground.neutron_intensity(q, sector="one")
two = ground.neutron_intensity(q, sector="two")
print(total.order, one.order, two.order)   # 3 3 4
```

For nonzero physical wavevector $\mathbf Q$, the unpolarized magnetic
weight contracts the moment tensor with
$\delta_{\alpha\beta}-\hat Q_\alpha\hat Q_\beta$. At $q=1$ along the chain,
only the two transverse components contribute. Each supplies $1/2$ per
spin at zero coupling. The following numbers are integrated weights per
spin, with unit form factor.

| Power of $\lambda$ | Connected equal-time | One particle | Two particles |
|---:|---:|---:|---:|
| 0 | 1 | 1 | 0 |
| 1 | 0.1 | 0.1 | 0 |
| 2 | 0.01 | −0.01 | 0.02 |
| 3 | 0.00116667 | 0.00083333 | 0.00033333 |

The one-particle result misses 0.02 at order two. The two-particle
weight supplies it. This equality through third order is a check of
this model at this momentum. Higher sectors can contribute in general.
A negative Taylor coefficient need not mean a negative intensity.

```python
common = min(total.order, one.order, two.order)
residual = [total.coefficients[n] - one.coefficients[n] - two.coefficients[n]
            for n in range(common + 1)]
print(max(map(abs, residual)))             # roundoff
```

The pair amplitudes here start at first order. Squaring amplitudes known
through third order fixes the weight through fourth order because an
unknown fourth-order amplitude multiplies a vanishing constant term.
The independent static calculation stops at third order. Never fill an
unknown coefficient with zero to extend a comparison.

### What the spectrum contains

For the unnormalized Fourier sums above and an excitation sector
$\mathcal P$, the zero-temperature spectral tensor per spin is

$$
S^{\mathcal P}_{AB}(q,\omega)=\frac{1}{N_s}
\sum_{n\in\mathcal P}
\langle 0|A(q)^\dagger|n\rangle\langle n|B(q)|0\rangle
\delta\bigl(\omega-(E_n-E_0)\bigr).
$$

There is no additional $2\pi$ in the energy integral. Summing over
all excited states and integrating over energy gives the equal-time
connected tensor. Selecting one or two particles restricts the sum.

```text
calc.add_excitations(*, levels=None, momenta=None, evaluate_at=None)
calc.add_two_particle(*, levels=None, momenta=None, evaluate_at=None, particle_grading=None)
calc.add_isolated_pair(*, bare_energy, momenta, particle_grading=None)
calc.add_dynamical_structure_factor(probes)
```

- `add_excitations` selects the one-particle sector. Choose local levels
  when needed. `momenta` and `evaluate_at` control the initial evaluation.
  `band_branches` gives formal energies. `spectrum` diagonalizes the
  truncated hopping matrix at a chosen coupling.
- A dynamical probe mapping alone requests one-particle amplitudes.
  A full `add_two_particle` calculation also includes the one-particle
  sector. Pair energies alone do not supply the matrix elements.
- For a [direct isolated family](pairs.md#select-one-family-directly), give the bare
  pair energy and a nonempty momentum list. Its poles are stored at those
  momenta. Use a separate calculation for the full pair sector.
  See [particle grading](sectors.md#how-spin-grading-works) for higher-spin references.

After the run, combine amplitudes with `probes=`. Circular channels need
the relative phase between amplitudes. Adding separately computed
intensities would discard it.

```python
circular = {"plus": {"Mx": 1, "My": 1j}, "minus": {"Mx": 1, "My": -1j}}
point = ground.spectrum([q], at=0, probes=circular)[0]
group = point["degenerate_groups"][0]
print(group["bands"], group["summed_tensor"][0][0])
line = ground.neutron_spectrum([q], at=0)[0]["groups"][0]
print(line["energy"], line["multiplicity"], line["intensity"])  # 1, 3, 1
```

The three degenerate members of the triplet form one energy group.
Its summed tensor is independent of the basis chosen inside the group.
A tensor entry is encoded as `[real, imaginary]`. The same `probes=` mapping works with
`pair_weight_series`, `pair_spectrum` and `pair_bound_series`.

```text
r.neutron_intensity(momentum, *, components=None, form_factor=1.0, direction=None, per='site', sector='static')
r.neutron_spectrum(momenta, *, components=None, form_factor=1.0, direction=None, per='site', sector='one', **options)
```

`neutron_intensity` returns an integrated series. `neutron_spectrum`
returns resolved energies and intensities. For `sector="two"` the
resolved calculation needs a relative-coordinate `cutoff`. A frequency
grid and Lorentzian width `eta` give a broadened spectrum. See
[interacting pairs](pairs.md#check-the-resolution) for the convergence checks.

GLC recognizes a complete unweighted Cartesian moment basis. If only
Cartesian spins are available, it applies the model's local $g$ matrices
and $\mu_B$. For arbitrary operators pass `components=(mx, my, mz)`
representing the laboratory moments, including all magnetic factors.
At $\mathbf Q=0$ supply a nonzero Cartesian `direction` for the limiting
projection. A scalar or callable `form_factor` multiplies amplitudes,
so a common factor of 0.5 multiplies intensity by 0.25. Automatic Cartesian
probes also accept a mapping of spin sites to form factors. The connected
weights exclude elastic Bragg peaks and experimental cross-section
prefactors. See [magnetic neutron weights](../python-interface.md#magnetic-neutron-weights)
for the full convention.

## Cost of reading a result

| Operation | Work performed |
|---|---|
| Named expectation, static derivative or real source combination | Read stored series or combine their coefficients. |
| First named equal-time query on a live floating thermal result lacking these data | Can start [one additional cluster pass](response.md#when-does-a-query-start-a-calculation). |
| New pair or momentum on saved equal-time data | Combine saved means and connected rows or Fourier transform them. Existing named tensors at requested momenta can be read directly. |
| Second moment | Weight the saved rows by squared distances and divide two series. |
| Integrated magnetic weight | Project and combine the saved equal-time tensor or transition amplitudes. |
| New spectrum | Evaluate hopping and amplitudes and solve the spectral problem. The interacting pair calculation depends on the relative-coordinate cutoff and can be much more expensive than a single-particle spectrum. |

The cost of **requesting** a measurement can differ substantially from
the cost of reading it. A response matrix for $p$ sources has $p^2$
entries, even when symmetry reduces the number of independent entries.
Equal-time calculations retain the separate positions of components and
their connected pairs. If only one linear combination matters, requesting
that operator directly can reduce storage. Save a basis instead if you
want to vary the combination later.

You can inspect the work in the source and equal-time passes separately.
For the same fifth-order chain, request both sets of measurements and
disable spatial symmetry reduction to make the counts easier to compare.

```python
both = glc.high_temperature(m, order=5, symmetry=False)
both.add_observable(glc.cartesian_spins())
both.add_covariances()
measured = both.run(threads=1)
print(measured["thermal_response"]["finite_traces"])
print(measured["static_calculation"]["finite_solves"])
```

This calculation uses 13 finite traces in the thermal response and 38
finite solves in the equal-time pass. The work per solve varies with
the support and the operators. The ratio of these counts does not give
the ratio of wall times.

Next, [calculate energy bands and resolved scattering intensities](excitations.md).
