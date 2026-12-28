# 4. Excitations and scattering

[Python guide](../python-interface.md) · [Observables](observables.md) · [Bound states and continua](pairs.md) · [Particle sectors](sectors.md)

A gap measurement needs excitation energies. A scattering experiment
also measures how strongly an operator connects the ground state to
each excitation. Start by choosing which states to follow from the
reference limit. You can change the path in momentum space and combine
saved operators after the calculation.

| Goal | Request before `run()` | Read from the result |
|---|---|---|
| Series for a single band | `add_excitations()` | `band_series(q)` for one retained flavor |
| Multiple branches or momentum derivatives | `add_excitations(levels=...)` | `branches(q, direction=u)` |
| Energies at a chosen coupling | `add_excitations()` | `spectrum([q], at=x)` |
| One-particle dynamical structure factor | `add_dynamical_structure_factor(probes)` | `spectrum([q])` or `neutron_spectrum([q])` |
| [Interacting pair spectrum](pairs.md) | `add_two_particle()` | `pair_bound_series([q])` for pole coefficients, `pair_spectrum([q], cutoff=R)` at finite coupling |
| [One family isolated at zero coupling](pairs.md#select-one-family-directly) | `add_isolated_pair(bare_energy=e, momenta=[q])` | `r.isolated_pair_series()` |

For either pair request, add dynamical probes if you need weights.
For [higher spins and composite sites](sectors.md), check what one
particle means before interpreting a band. All the examples in this
chapter use floating-point zero-temperature expansions. Run each page
in a fresh Python session. Energies are relative to the ground state.
Momenta are in reciprocal lattice units of the **chosen translation cell**.

## A magnon on a polarized chain

Take a spin-half chain of unit spacing in a longitudinal field. Absorb
the magnetic factors into the field and use exchange units,

$$
H(\lambda)=-3\sum_j S_j^z
-\lambda\sum_j(S_j^xS_{j+1}^x+S_j^yS_{j+1}^y).
$$

The reference state has every spin up. Reversing one spin costs 3.
The transverse exchange moves that reversal one step with matrix
element $-\lambda/2$ and conserves the number of reversed spins.
The resulting dispersion is exactly $3-\lambda\cos(2\pi q)$.

```python
import glc

xy = [[-1, 0, 0], [0, -1, 0], [0, 0, 0]]
chain = glc.model(field=[0, 0, 3])
site = chain.add_spin(0.5)
chain.add_exchange(site, site, [1], xy)
magnon = glc.high_field(chain, order=4)
magnon.add_excitations(momenta=[[0]], evaluate_at=1)
simple = magnon.run(threads=1)
hop = simple.hopping[0, 0, (1, 0, 0)]
gap = simple.band_series([0])
print(hop)
print(gap.coefficients, gap(1))
```

The call returns `(3.0, -1.0, 0.0, 0.0, 0.0)` and the gap is 2 at
$\lambda=1$. We know the minimum is at $q=0$ from the dispersion.
In general, evaluating at a single momentum gives an energy there.
Establish the minimum over the Brillouin zone and all relevant branches
before calling it the gap.

```text
calc.add_excitations(*, levels=None, momenta=None, evaluate_at=None)
calc.add_dynamical_structure_factor(probes)
r.band_series(momentum)
r.branches(momentum, *, direction=None, order=None)
r.band_branches(momenta, *, direction=None, order=None)
r.one_particle_weight(probe, *, momentum)
r.spectrum(momenta, *, at=1.0, order=None, probes=None)
```

- `momenta` and `evaluate_at` on the request set the initial evaluation
  saved under `r["bands"]`. Later calls to `spectrum` take their own `at`
  and `order`. The default uses the full known order at $\lambda=1$.
- A **flavor** is a retained excitation on a basis site or block.
  `r["excitation_flavors"]` gives its `index`, `site_index` and
  `local_level`. See [level selection](sectors.md#choose-the-local-states)
  for the defaults and explicit lists. `band_series` requires exactly
  one flavor, even when two flavors happen to have the same energy.
- A dynamical request on its own includes the one-particle calculation.
  Add `add_excitations` to specify levels or the initial evaluation.
  Omit dynamical probes for energies alone. Thermal calculations do not
  provide these spectra. The [rational Ising route](accuracy.md#when-to-request-rational-arithmetic)
  supports a restricted energy calculation.

### Reading a hopping coefficient

In `simple.hopping[0, 0, (1, 0, 0)]` the first two integers are the
row and column **flavors**. The triple is the column cell minus the row
cell, padded with zeros. The value is a tuple of complex coefficients
in ascending power. Here `hop[1]` is $-1/2$. The reverse link gives
the other half of the cosine. The energy 3 comes from the diagonal
entry at zero displacement. Missing entries in a computed sparse
table vanish through the known order. A run without excitations has
no hopping data.

For positions $r_a$ in fractional coordinates and hopping coefficients
$t^{(n)}_{ab}(R)$, the matrix through order $N$ is

$$
T_{ab}(q,\lambda)=
\sum_{n=0}^{N}\lambda^n\sum_R t^{(n)}_{ab}(R)
 e^{2\pi i q\cdot(R+r_b-r_a)}.
$$

Hermiticity relates $t^{(n)}_{ab}(R)$ to $t^{(n)*}_{ba}(-R)$. Use
the result methods for the Fourier transform. They retain the basis
positions and the full complex hopping.

## Exact product vacua

For a polarized product that stays an eigenstate of the Hamiltonian at
every coupling, use `algorithm="virtual"` to compute one-particle hopping
directly on the infinite lattice. The default remains `"clusters"` for
excitations. The virtual calculation includes the vacuum energy and works
with the usual hopping, spectrum and band readers.

```python
import glc

magnet = glc.model(field=[0, 0, 1])
a = magnet.add_spin(0.5)
magnet.add_exchange(a, a, [1], [[0.25, 0.375, 0.0625],
                                [-0.375, 0.25, 0.125],
                                [-0.0625, -0.125, 0.25]])
virtual = glc.high_field(magnet, order=8, algorithm="virtual")
virtual.add_excitations()
result = virtual.run()
forward = result.hopping[0, 0, (1, 0, 0)]
assert abs(forward[1] - (0.125 - 0.1875j)) < 1e-14
bands = result.spectrum([[0.137]], at=0.2)
counts = result["virtual_hopping"]["cumulative_states"]
```

Here each bond can reverse a single spin. Its contributions to the vacuum
cancel between the left and right neighbors. The solver checks this
cancellation at every basis site, including translated bonds and onsite
counterterms. It also checks each bond for simultaneous creation of two
spin deviations. Both tests use exact arithmetic on the represented inputs.
A tiny symmetry-breaking term, even from rounding a rotated tensor, can
therefore cause refusal. Use the cluster algorithm if the vacuum check fails.
An exact eigenstate can still cease to be the ground state at a level crossing.

The reference can have different spin lengths, axes and gaps. Use an
ordinary spin model with bilinear exchange, a nonzero local field and
optionally `reference_fields`. Spin-half sites accept any Hermitian onsite
matrix. Larger spins accept an additional scalar and a diagonal term
linear in the global spin z component. The largest local flip gap must
lie strictly below twice the smallest, with a numerical safety margin.
This sufficient condition separates the one-flip block from every higher
reference sector, including states outside the search. The solver rejects
unsupported inputs without changing algorithms.

Use floating or, when built, quad arithmetic. Request only
`add_excitations()` with the default one flip per site. Optional momenta
and `evaluate_at` are supported. Leave the Bloch options enabled and omit
point-group symmetry, additional probes, level selection and pair requests.
The implementation accepts orders through 32 subject to resource limits.

Each virtual state records occupied sites and their spin deviations up to
translation. A returning path of order $N$ can visit a state at distance
$d$ from the one-flip space only if $2d\le N$. At odd order an extra
transition within the outer shell is possible. Edge translations are
added directly to the hopping displacements, so no Fourier grid or
finite box is needed. The intermediate-normalized wave operator $\Omega$
gives $A=P H\Omega$ for the vacuum-subtracted Hamiltonian. With
$R=(\Omega^\dagger\Omega)^{1/2}$ the reported block obeys $C R=R A$.
This uses the same normalized projective convention as the cluster solver.

Inspect `result["virtual_hopping"]` for cumulative configuration counts by
distance, the reference gap margin and the largest coefficient-level
Hermiticity residual. The cluster count is zero. Use `limits` to bound
`max_states` (translation classes), `max_support_workspace_bytes` (graph)
and `max_local_workspace_bytes` (spin preparation and wave recursion).
The latter two limits apply across all workers. The reported preparation
estimate and peak graph and wave allocations exclude result serialization
and allocator overhead. Allow extra memory for the process. Progress
reports the completed distance and cumulative state count.

## Two bands from the same exchange

Double the unit cell and alternate the two local fields between 3
and 5. There is still exactly one reversed spin in this sector.
The cell length is 2. Each link has length half a cell. The default
`add_site` coordinates are Cartesian, so the second site is at 1.
Its fractional coordinate is $1/2$. This distinction matters for
the interference between amplitudes on the two sites.

```python
def two_sites(hb):
    cell = glc.unit_cell([2])
    a = cell.add_site([0])
    b = cell.add_site([1])                  # Cartesian, half a cell
    m = glc.model(cell, spin=0.5)
    m.set_field(a, [0, 0, 3])
    m.set_field(b, [0, 0, hb])
    m.add_exchange(a, b, [0], xy)
    m.add_exchange(b, a, [1], xy)
    return m

calc = glc.high_field(two_sites(5), order=4)
calc.add_excitations(momenta=[[0]], evaluate_at=0.5)
calc.add_dynamical_structure_factor(glc.cartesian_spins())
bands = calc.run(threads=1)

bands.save("alternating-fields.json")
r = glc.Result.load("alternating-fields.json")
print(r["excitation_flavors"])
print(r["bands"][0]["lambda"])      # 0.5
```

The links at displacements $\pm 1/2$ give a real off-diagonal
element. The two eigenvalues of the Bloch matrix are

$$
T(q,\lambda)=
\begin{pmatrix}
3 & -\lambda\cos(\pi q) \\
-\lambda\cos(\pi q) & 5
\end{pmatrix},\qquad
E_\pm=4\pm\sqrt{1+\lambda^2\cos^2(\pi q)}.
$$

### Formal series or evaluated energies?

At one momentum, unpack the branches in order. Each branch has a
`multiplicity` and an `energy` series. Its `slope` and `curvature` are
series when the directional derivatives are resolved. Both are `None`
without a direction or at an unresolved crossing.

```python
lower, upper = r.branches([0], direction=[1])
print(lower.energy.coefficients)
print(lower.curvature.coefficients)
taylor = lower.energy
```

For a list of momenta, `band_branches` gives the full records including
the splitting order and derivative status.

```python
quarter, = r.band_branches([[0.25]], direction=[1])
print(quarter["branches"][0]["slope"])

path = [[i / 8] for i in range(9)]
points = r.spectrum(path, at=1, order=4)
print(taylor(1), points[0]["energies"][0])   # 2.625, 2.585786...
```

`band_branches` expands the eigenvalues in $\lambda$. The list
`branches` groups equal series by `multiplicity`. The branch energies
are ordinary Taylor coefficients starting at power zero. The lower
branch at zero momentum is $3-\lambda^2/2+\lambda^4/8+O(\lambda^6)$.
Its first correction comes from mixing with the other flavor.
Diagonalizing each coefficient matrix separately would miss it.

`spectrum` evaluates the matrix polynomial first and then diagonalizes
it. In this example the matrix happens to be exact already at first
order, so the lower eigenvalue at $\lambda=1$ is $4-\sqrt{2}$.
In general both procedures have a truncation error. Diagonalization
can generate powers beyond the known order without determining their
full coefficients. Use the formal series for Padé analysis. Check
several truncations when interpreting evaluated energies.

### Slopes, curvatures and crossings

`direction=u` asks for the first two derivatives along $q+t u$.
The entries of `slope` and `curvature` are series for $\partial_t E$
and $\partial_t^2 E$ at $t=0$. The curvature includes the factor of
two from differentiating $t^2$. The direction is in reciprocal lattice
units, with its supplied magnitude. Here the lower branch at $q=0$
has zero slope and curvature $\pi^2\lambda^2-\pi^2\lambda^4/2+\cdots$.
For a one-dimensional cell of length $a$, a derivative with respect
to physical wave number is $a/(2\pi)$ times the derivative with
respect to $q$.

Set the second field to 3. The original chain is now described with
a doubled period. The folded branches cross at $q=1/2$.

```python
folded = glc.high_field(two_sites(3), order=4)
folded.add_dynamical_structure_factor(glc.cartesian_spins())
uniform = folded.run(threads=1)
center, edge = uniform.band_branches([[0], [0.5]], direction=[1])
print(center["branches"][0]["splitting_order"])   # 1
crossing, = edge["branches"]
print(crossing["multiplicity"], crossing["derivative_status"])
print(crossing["energy"])                         # [3, 0, 0, 0, 0]
```

`splitting_order` indicates when a branch separates from its partners.
At the zone center it takes one power of exchange. At the crossing
the eigenvalues coincide through every computed order. The common
energy survives with multiplicity two and status `unresolved_crossing`.
The slopes and curvatures are absent. A missing slope cannot be
interpreted as zero. To follow a branch, sample both sides and use
symmetry or spectral weight to track its character.

## Dynamical structure factor

The saved two-field result already contains the three Cartesian spin
amplitudes. Recombine them into $S^- = S^x-i S^y$ and $S^+ = S^x+i S^y$
along the new path without another cluster expansion.

```python
circular = {"lowering": {"Sx": 1, "Sy": -1j},
            "raising": {"Sx": 1, "Sy": 1j}}
scattering = r.spectrum(path, at=1, probes=circular)
zero, translated = scattering[0], scattering[-1]
for p in (zero, translated):
    print(p["q"], p["energies"])
    print(p["probes"][0]["band_weights"])
    print(p["probes"][1]["band_weights"])
```

The raising operator annihilates the polarized ground state. The lowering
operator creates one reversal with unit integrated weight per spin.
At $q=1$ the wavevector differs from $q=0$ by a reciprocal lattice
vector. The phase difference between the two sites reverses the
interference in the scattering amplitude.

| $q$ | Lower energy | Upper energy | Lowering weight, lower band | Lowering weight, upper band |
|---:|---:|---:|---:|---:|
| 0 | 2.585786 | 5.414214 | 0.853553 | 0.146447 |
| 1 | 2.585786 | 5.414214 | 0.146447 | 0.853553 |

For $A_\alpha(q)$ in the [positive Fourier convention](correlations.md#basis-phases)
write $f_{n\alpha}=\langle n,q|A_\alpha(q)|0\rangle/\sqrt{N_s}$,
where $N_s$ counts all physical spins. Each line contributes
$f_{n\alpha}^* f_{n\beta}\,\delta(\omega-E_n)$ to the spectral tensor.
Combining amplitudes preserves the interference term between $x$ and
$y$. Adding the two diagonal intensities would give the same answer
for both circular polarizations.

Read an integrated series at a saved momentum directly by probe name.
The coordinates must match one saved point, with trailing zeros optional.
GLC does not fold momenta across reciprocal lattice vectors because the
basis phases can change. This lookup uses the saved coefficients directly.

```python
weight = r.one_particle_weight("Sx", momentum=[0])
print(weight.coefficients)
```

At a new momentum use `point, = r.spectrum([q], at=x)`.
`point.total_weight_series("Sx")` returns the integrated Taylor series.
`point.total_weight("Sx")` sums the evaluated line intensities at $x$.
The original dictionary entries remain available for tensor work.

| Field in a point from `spectrum` | How to read it |
|---|---|
| `energies[n]` | Excitation energy at the requested coupling, sorted by energy at each momentum. |
| `probes[i]["band_weights"][n]` | Diagonal intensity of probe $i$ on band $n$. |
| `band_tensors[n][i][j]` | Ordered tensor at that coupling, stored as `[real, imaginary]` in probe order. |
| `degenerate_groups` | Lists of band indices and the corresponding `summed_tensor`. Use each group once. |
| `total_tensor_series[k][i][j]` | Coefficient of power $k$ summed over the retained one-particle bands. |
| `probes[i]["total_weight_series"]` | Diagonal integrated series with its own `known_order` and `coefficients`. |

The integrated series uses a coefficient convolution. Squaring
evaluated amplitudes also keeps some higher powers. General individual
band intensities are returned at the chosen coupling. The total
series is the quantity available for order-by-order weight checks.

### Degenerate lines and neutron weights

At the folded crossing, the eigenvectors may rotate inside their
two-dimensional eigenspace. Only the sum of the tensors is independent
of that choice.

```python
edge_point, = uniform.spectrum([[0.5]])
level, = edge_point.levels
print(level.energy, level.multiplicity, level.weight("Sx"))  # 3, 2, 0.25

# For an off-diagonal response, read the complex tensor in probe order.
group, = edge_point["degenerate_groups"]
print(group["summed_tensor"][0][1])    # [0, 0.25]

magnetic, = r.neutron_spectrum([[0]], direction=[1, 0, 0])
print(magnetic["integrated_intensity"])  # 0.25
```

The neutron call uses the saved Cartesian spin probes with the model's
unit magnetic factors. A limiting wavevector along $x$ projects onto
$y,z$. Only $S^y$ has one-particle weight here. For a nonzero wavevector,
the physical reciprocal vector sets the projection. See
[magnetic weights and form factors](correlations.md#integrated-neutron-weight)
for units, other choices of probes and integrated series.

Continue with [bound states and the scattering continuum](pairs.md).
