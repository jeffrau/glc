# Bound states and the scattering continuum

[Python guide](../python-interface.md) · [Excitations](excitations.md) · [Particle sectors](sectors.md)

How much of a pair excitation appears as a sharp line? For the chain
below, a bond operator at zero momentum creates a bound state with
weight $3/16$ and scattering states carrying the remaining $1/16$
per spin. We will recover both numbers from a fourth-order Ising
expansion, check the isolated pole by a second calculation and
repeat the expansion with a different reference.

![Energy and scattering intensity of the two-spin-flip states in an XXZ chain](figures/xxz-pairs.png)

*Left, the bound-state energy and scattering interval versus total
momentum. Right, the spectrum at $q=0$ on the same energy scale.
The imposed Lorentzian half width is 0.08. The continuum contribution
is the sum over the scattering levels with the bound line removed
before broadening. All energies use the longitudinal exchange as unit.*

For a one-particle excitation coupled explicitly to pairs, see the
[experimental joint Hamiltonian](experimental.md). It requires a separate
cluster calculation.

## Which calculation do I need?

| Starting point | Python route | What it gives |
|---|---|---|
| You want the continuum, several pair states or the freedom to change momentum later. | `calc.add_two_particle()` | Real-space hopping, irreducible pair interactions and optional transition amplitudes. |
| You have those data and want the Taylor coefficients of isolated poles. | `r.pair_bound_series([q])` | Formal energies and, with probes, exclusive weight tensors. The poles may first separate at positive order. |
| You have those data and want the spectrum at a chosen coupling. | `r.pair_spectrum([q], cutoff=R, at=x)` | Continuum estimates, discrete levels and optional intensities. |
| You only need one family separated in the reference Hamiltonian. | `calc.add_isolated_pair(bare_energy=e, momenta=[q])` | Direct pole series and optional weights at the requested momenta. This is a separate cluster expansion. |

A full pair calculation requires separation of the retained sector
from external configurations coupled to it in perturbation theory.
An exact resonance, for example between two and four spin flips in
an Ising reference, can give a zero denominator. An isolated family
at a different energy can still be admissible. It must pass its own
separation checks. Increasing the relative-coordinate cutoff cannot
repair a singular perturbative denominator. See
limitations of the pair expansion.

## A chain with an exact bound state

Use a spin-half ferromagnet in a longitudinal field, with both the
field and the diagonal exchange in $H_0$,

$$
H(\lambda)=-2\sum_j S_j^z-\sum_j S_j^z S_{j+1}^z
-\frac{\lambda}{2}\sum_j(S_j^x S_{j+1}^x+S_j^y S_{j+1}^y).
$$

At $\lambda=0$ a single reversed spin costs 3. Two widely separated
reversals cost 6. Adjacent reversals share two domain walls between
them and cost 5. Their attraction is one energy unit.

The bond probe
$D_j=S_j^x S_{j+1}^x-S_j^y S_{j+1}^y$
creates an adjacent pair with amplitude $1/2$. Its Fourier transform
uses the bond midpoint. A single spin operator cannot create a pair
from this vacuum because the Hamiltonian conserves total $S^z$.
The example therefore measures a bond structure factor.

```python
import math
import glc

m = glc.model(field=[0, 0, 2])
a = m.add_spin(0.5)
link = m.cell.bond(a, a, [1])
m.add_exchange(link, [[-0.5, 0, 0], [0, -0.5, 0], [0, 0, -1]])
d = glc.bond_operator(link, [[1, 0, 0], [0, -1, 0], [0, 0, 0]])

def expansion():
    return glc.ising(m, axes={a: [0, 0, 1]}, order=4, algorithm="clusters")

path = [[0], [0.25], [0.5]]
calc = expansion()
calc.add_two_particle()
calc.add_dynamical_structure_factor({"D": d})
full = calc.run(threads=1)
full.save("xxz-pairs.json")
```

The [figure script](figures/plot_pairs.py) can redraw the figure from
`xxz-pairs.json` with Matplotlib. The calculations on this page need
only GLC and the Python standard library.

### What GLC stores

```text
calc.add_two_particle(*, levels=None, momenta=None, evaluate_at=None, particle_grading=None)
calc.add_isolated_pair(*, bare_energy, momenta, particle_grading=None)
r.pair_weight_series(momenta, *, probes=None)
```

The full request includes the one-particle sector. Use interaction
clusters for the Ising route. `momenta` and `evaluate_at` control
initial evaluations. `levels` selects the retained flavors of a
local-product model. See [particle sectors](sectors.md) for spin
grading and the distinction between a local double and two blocks.
Adding dynamical probes computes the vacuum-to-pair amplitudes needed
by all the intensity queries below.

```python
adjacent = (0, 0, (1, 0, 0))
interaction = full.two_particle.interaction[adjacent, adjacent, (0, 0, 0)]
print(interaction)                     # (-1+0j, 0j, 0j, 0j, 0j)
print(full.band_series([0]).coefficients)   # (3, -0.5, 0, 0, 0)
weights, = full.pair_weight_series([[0]])
integrated = [t[0][0][0] for t in weights["total_tensor_series"]]
print(weights["known_order"], integrated)  # 4, [0.25, 0, 0, 0, 0]
```

Each key of `interaction` is `(row_pair, column_pair, translation)`.
A pair `(a, b, relative)` has flavor `a` in the anchor cell and `b` in
the cell displaced by `relative`. The final translation is the column
anchor minus the row anchor. Translations are integer triples. The
pair basis counts an unordered pair once. The sparse interaction
stores the remainder after removing vacuum and independent single-particle
contributions. It is added to the free pair Hamiltonian when solving
the relative motion. Here it contributes $-1$ for separation one.

`pair_weight_series` integrates over the **entire retained pair
sector**. `total_tensor_series[n][i][j]` is a `[real, imaginary]` pair
at power $n$ in the reported probe order. In this example all the
weight is in that sector and the total is constant. In general,
if the amplitudes are known through $N$ and start at $d$, the
product is fixed through $N+d$. This uses zeros of the real-space
amplitudes. Read `known_order`. The order of a single pole's weight
can differ.

## Solve the relative motion by hand

At fixed total momentum $q$, label the basis by the separation
$r=1,2,\ldots$. Either spin can hop. Their contributions combine
into a matrix element $-t$, with $t=\lambda\cos(\pi q)/2$.
For $r\ge 2$ the diagonal energy is 6, while for $r=1$ it is 5,

$$
(E-6)u_r=-t(u_{r-1}+u_{r+1}),\qquad
(E-5)u_1=-t u_2.
$$

Traveling waves in the bulk have energies in
$[6-2|t|,6+2|t|]$. Substituting $u_r=u_1 z^{r-1}$ in both equations
gives $z=t$. For $|t|<1$ normalization gives $|u_1|^2=1-t^2$.
Only the first site in this relative coordinate couples to $D$.
The energy and weights per spin are therefore

$$
E_b=5-t^2,\qquad
W_b=\frac{1-t^2}{4},\qquad W_{\rm scatt}=\frac{t^2}{4}.
$$

At $q=0$ and $\lambda=1$ the continuum begins at 5. The pole at 4.75
has binding energy 0.25. At $q=1/2$ hopping in the relative coordinate
vanishes, the continuum collapses to energy 6 and the probe puts its
entire weight on the bound state.

## Extract the formal pole series

```text
r.pair_bound_series(momenta, *, cutoff=None, fixed_cutoff=False, order=None, mesh=32, max_dimension=2048, tolerance=1e-07, relative_parity=None, relative_axis=0, flavor_exchange=None, probes=None)
```

```python
formal = full.pair_bound_series(path)
origin = formal[0]
print(origin["status"], origin["cutoff_history"])
print(origin["splitting_order"], origin["shells"][0]["continuum"])
pole, = origin["shells"][0]["poles"]
print(pole["status"], pole["energy"])       # bound [5, 0, -0.25, 0, 0]
residue = [t[0][0][0] for t in pole["tensor"]]
print(pole["tensor_order"], residue)        # 4 [0.25, 0, -0.0625, 0, 0]
```

A **shell** collects states for the leading splitting problem. In this
Ising example the attraction is already present at power zero.
The formal continuum at this step is the point $[6,6]$. The width
at finite $\lambda$ enters the [evaluated spectrum](#resolve-the-continuum).
For several bare energies inspect every shell, its `poles` and its
`rejected` candidates. Unpacking a single pole is specific to this example.

- `energy` contains excitation energies in ascending power. The
  `status` labels `bound`, `antibound` and `in_gap` mean below, above
  and in a gap of the scattering intervals for small positive $\lambda$.
- `tensor[n][i][j]` is the coefficient of the **exclusive** weight on
  that pole. A multiplet has one summed tensor and a `multiplicity`.
  Check `vector_order`, `amplitude_order` and `tensor_order` separately.
  `probes=` recombines saved amplitudes as in the [one-particle example](excitations.md#dynamical-structure-factor).
- `order` can shorten the series. `mesh` controls the continuum estimate.
  `tolerance` sets the numerical tests on the pole coefficients and
  exterior residual. The optional [parity and flavor projections](sectors.md#resolve-a-symmetry-channel)
  require an invariant subspace.

### When a small radius misses the pole

The radius limits the largest absolute component of the relative cell
separation. GLC normally chooses it per momentum and increases it
when a candidate fails a size or exterior check. Supply `cutoff` as
a starting minimum. Use `fixed_cutoff=True` to inspect a specific
radius. Here we deliberately force a failure.

```python
small, = full.pair_bound_series([[0]], cutoff=3, fixed_cutoff=True)
grown, = full.pair_bound_series([[0]], cutoff=3)
print(small["status"], small["shells"][0]["rejected"])
print(grown["status"], grown["cutoff_history"])
```

The forced radius 3 gives `no_resolved_pole` with reason
`exterior_residual`. The coefficient of order four of the wavefunction
reaches separation five, since $u_r\propto t^{r-1}$. Automatic growth
tries radii 3, 4 and 6 here and recovers the pole. Check the final
`comparison_cutoff`, `cutoff_error` and `leakage`. The last two are
reported on the accepted pole. These checks reuse the saved expansion.

`max_dimension` limits the number of rows before projection. A minimum
radius or required operator support that cannot fit raises an error.
If a further increase cannot fit, inspect `cutoff_limited` and the
remaining rejections. An overlap with the mesh enclosure may require
a finer mesh. An empty search does not exclude a threshold pole or
binding that appears only at finite coupling.

## Select one family directly

The reference already separates the adjacent pairs at energy 5.
If only those poles matter, choose the reference excitation energy.
The direct route retains the whole family at that energy.

```python
selected = expansion()
selected.add_isolated_pair(bare_energy=5, momenta=path)
selected.add_dynamical_structure_factor({"D": d})
direct = selected.run(threads=1)
family = direct["isolated_pair"]
p0 = family["momenta"][0]
isolated, = p0["poles"]
energy = direct.series(isolated["series_key"])
weight = direct.series(p0["weight_series_keys"][0])
print(family["bare_status"], family["free_pair_separation"])  # bound 1
print(energy.coefficients)
print(weight.coefficients)
```

Here the pole agrees through fourth order with the full calculation
at all three momenta. `series_key` belongs to an individual energy.
`weight_series_keys` gives the total family weight for each probe.
Use each pole's `tensor` for its share if the family splits.

This route can avoid solving a large pair sector. `direct.two_particle`
is `None`. For a different path rerun the direct request with the new
momenta. To obtain continuum intensities, use the full pair calculation.
See isolated-pair series for the separation tests.

### Change the expansion and keep the physical Hamiltonian

In a high-field expansion of the same model all exchange enters
$\lambda V$. The two free reversals cost 4 at $\lambda=0$.
Selecting `bare_energy=4` directly would include the free continuum.
Instead use the full calculation and let the first-order interaction
separate a pole.

```python
high = glc.high_field(m, order=4)
high.add_two_particle()
high.add_dynamical_structure_factor({"D": d})
polarized = high.run(threads=1)
leading, = polarized.pair_bound_series([[0]])
shell, = leading["shells"]
field_pole, = shell["poles"]
print(leading["splitting_order"], shell["continuum"])  # 1, [[1, 3]]
print(field_pole["energy"])                           # [4, 0.75, 0, 0, 0]
print(field_pole["tensor_order"])                     # 3
```

Here `continuum` reports the interval of **first-order coefficients**
at $q=0$. The energies range from $4+\lambda$ to $4+3\lambda$ for
positive $\lambda$. The pole energy is $4+0.75\lambda$.
Its weight approaches $3/16$ as $\lambda\to0^+$. The leading
eigenvector already contains a tail. With a first-order splitting,
a fourth-order Hamiltonian determines the eigenvector through third
order. The probe has a nonzero bare amplitude, so the pole tensor also
stops at third order. Both references reproduce the same pole energy
and weight at $\lambda=1$ in this solvable case.

## Resolve the continuum

```text
r.pair_spectrum(momenta, *, cutoff, at=1.0, order=None, mesh=32, max_dimension=2048, frequencies=None, eta=None, probes=None)
```

At fixed total momentum the relative coordinate lives on an infinite
lattice. GLC truncates it at a **specified** radius `cutoff` and solves
the resulting open problem. The underlying linked-cluster series
describes the thermodynamic limit. A larger radius gives a denser
set of scattering levels. It leaves the expansion order unchanged.

```python
momenta = [[i / 128] for i in range(65)]
dispersion = full.pair_spectrum(momenta, cutoff=48, mesh=64)
for p in dispersion[::32]:
    bound, = [c for c in p["candidates"] if c["status"] == "bound"]
    print(p["q"], bound["energy"], p["continuum"])
```

| $q$ | Bound energy | Scattering interval |
|---:|---:|---:|
| 0 | 4.75 | [5, 7] |
| 0.25 | 4.875 | [5.292893, 6.707107] |
| 0.5 | 5 | [6, 6] |

`continuum` estimates the union of free intervals from all
$\epsilon_a(k)+\epsilon_b(q-k)$ using the one-particle bands.
`mesh` is an even number of points per direction for this calculation.
`enclosure` gives conservative intervals for the truncated Hamiltonian.
`box_energies` lists the discrete open-system eigenvalues.
An exterior level is a candidate. Check its status, `edge_distance`,
`cutoff_shift`, `leakage` and `residual`. A level with status
`unresolved` needs further checks before assigning a binding energy.

### From levels to a structure factor

```python
grid = [4.3 + i / 100 for i in range(311)]
width = 0.08
point, = full.pair_spectrum([[0]], at=1, order=4, cutoff=128, mesh=128,
                            frequencies=grid, eta=width)
response = point["response"]
candidate, = [c for c in point["candidates"] if c["status"] == "bound"]
index = candidate["box_index"]
line = next(g for g in response["groups"]
            if g["first"] <= index < g["first"] + g["multiplicity"])
line_weight = line["tensor"][0][0][0]
total_weight = response["total_tensor"][0][0][0]
intensity = [tensor[0][0][0] for tensor in response["structure_factor"]]
print(line["energy"], line_weight)                   # 4.75, 0.1875
print(total_weight, total_weight - line_weight)      # 0.25, 0.0625
print(response["sum_rule_residual"])
```

Supply `frequencies` and a positive `eta` together to obtain
`structure_factor`. For this single probe, `intensity` is the
diagonal entry at each frequency,

$$
S_D(q,\omega)=\sum_g W_g\,
\frac{\eta}{\pi[(\omega-E_g)^2+\eta^2]}.
$$

Each group counts once, including all degenerate states. Match the
candidate's `box_index` to the interval beginning at `first` with
length `multiplicity`. A candidate index is an index into
`box_energies`. It can differ from the group index.

The sum of the unbroadened group tensors should reproduce
`response["total_tensor"]`. `sum_rule_residual` checks this identity
within the retained sector. A finite frequency grid misses some
Lorentzian tails. Here there is exactly one discrete pole, so
subtracting its weight leaves the continuum weight. Other models may
have several discrete groups. A small residual alone says nothing
about contributions from higher particle sectors.

### Check the resolution

```python
samples = []
for radius in (16, 32, 64, 128):
    p, = full.pair_spectrum([[0]], cutoff=radius, mesh=128,
                            frequencies=[6], eta=width)
    value = p["response"]["structure_factor"][0][0][0][0]
    samples.append(value)
    print(radius, value)
```

For $\eta=0.08$ at $\omega=6$ the intensity changes from 0.035788 to
0.033526, 0.033325 and 0.033324. The bound energy converges much faster.
Check the radius at fixed width before reducing the width. `eta` is
instrumental or numerical broadening. It supplies no decay lifetime.
Vary `mesh` independently for the continuum edges and compare successive
expansion orders at the physical coupling. The dense relative matrix
can grow rapidly with dimension and the number of flavors. Use
`max_dimension` to bound its size. The pair reference
gives the dimension formula and the isolation criteria.

### Compare with the infinite chain

At $q=0$ and $\lambda=1$ we can check the full line shape, including
the continuum. Put $z=\omega+i\eta$. Removing the first site of the
relative chain leaves a uniform semi-infinite tail with diagonal energy
6 and hopping $-1/2$. Its surface Green function obeys
$g_{\rm tail}=1/(z-6-g_{\rm tail}/4)$, since removing one more site
leaves an identical tail. Attach the first site at energy 5 to obtain
$G_{11}=1/(z-5-g_{\rm tail}/4)$. Choose the root with negative imaginary
part for $g_{\rm tail}$. The probe has strength $1/2$ on this site,
so $S_D=-\operatorname{Im}G_{11}/(4\pi)$.

```python
import cmath

def infinite_chain(omega, eta):
    z = omega + 1j * eta
    root = cmath.sqrt((z - 6)**2 - 1)
    if root.imag < 0:
        root = -root
    g = 1 / (z - 5 - (z - 6 - root) / 2)
    return -g.imag / (4 * math.pi)

error = max(abs(i - infinite_chain(w, width)) for i, w in zip(intensity, grid))
print(error)   # about 8.1e-11
```

This compares every grid point with the exact result at the same
width. The small error at radius 128 measures the quality of the
relative-coordinate approximation in this example. Here the effective
pair Hamiltonian is already exact at first order by spin conservation.

Next, [choose higher-spin and block excitation sectors](sectors.md).
