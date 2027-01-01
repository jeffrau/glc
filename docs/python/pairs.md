# Bound states and the scattering continuum

[Python guide](../python-interface.md) · [Pair API](api.md#pair-results) · [Excitations](excitations.md) · [Particle sectors](sectors.md)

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
| You have saved pair amplitudes and want the integrated weight series. | `r.pair_weight_series([q])` | `point.total_weight(name)` through the last known power of the full pair weight. |
| You have a full pair calculation and want the Taylor coefficients of isolated poles. | `r.pair_bound_series([q])` | Formal energies and, with probes, exclusive weight tensors. The poles may first separate at positive order. |
| You have those data and want the spectrum at a chosen coupling. | `r.pair_spectrum([q], cutoff=R, at=x)` | Continuum estimates, discrete levels and optional intensities. |
| You want isolated poles or broadened intensities for spatially extended pairs. | [`r.pair_spectrum([q], solver="green", at=x)`](#projected-green-function) | Momentum-grid calculation with a convergence check. Requires NumPy. |
| You only need one family separated in the reference Hamiltonian. | `calc.add_isolated_pair(bare_energy=e, momenta=[q])` | Direct pole series and optional weights at the requested momenta. This is a separate cluster expansion. |

For full interactions without pair transition probes, the optional
[abstract graph solver](abstract-graphs.md#reducing-pair-calculations)
can reduce the number of finite solves and independent matrix elements.

A full pair calculation requires separation of the retained sector
from external configurations coupled to it in perturbation theory.
An exact resonance, for example between two and four spin flips in
an Ising reference, can give a zero denominator. An isolated family
at a different energy can still be admissible. It must pass its own
separation checks. Increasing the relative-coordinate cutoff cannot
repair a singular perturbative denominator. See
[how to diagnose a reference failure](performance.md#a-reference-failure-needs-a-physical-decision).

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
The example therefore measures a bond structure factor. In the code,
`"D"` is the name we give this bond probe. Use the same name when
reading its weights.

```python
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

### Read the bound line and the continuum weight

At $q=0$ and $\lambda=1$, ask for the spectrum at one momentum.
The cutoff sets the largest separation in the open chain. The
[resolution check](#check-the-resolution) below tests this choice.

```python
point, = full.pair_spectrum([[0]], at=1, cutoff=128, mesh=128)
line, = point.bound_states
print(line.energy, line.weight("D"))                         # 4.75  0.1875
print(point.continuum_weight("D"), point.total_weight("D"))  # 0.0625  0.25
```

The bound line carries three quarters of the pair weight. Both
weights come from the unbroadened levels. No frequency grid is needed.
Here we expect one bound state. For an unknown model, iterate over
`point.bound_states` and check `point.unresolved`. The names in
`point.probes` are the labels supplied to the calculation or to
`probes=` when recombining amplitudes.

The [figure script](figures/plot_pairs.py) reads `xxz-pairs.json`.
With Matplotlib installed, run `python docs/python/figures/plot_pairs.py`
from the repository root. The calculations on this page need only GLC
and the Python standard library.

### What GLC stores

```text
calc.add_two_particle(*, levels=None, momenta=None, evaluate_at=None, particle_grading=None)
calc.add_isolated_pair(*, bare_energy, momenta, particle_grading=None)
r.pair_weight_series(momenta, *, probes=None)
r.isolated_pair_series()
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
integrated = weights.total_weight("D")
print(integrated.order, integrated.coefficients)  # 4 (0.25, 0, 0, 0, 0)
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
sector**. Its `total_weight("D")` is a `glc.Series`. If the amplitudes
are known through $N$ and start at $d$, the product is fixed through
$N+d$. GLC uses exact zeros of the real-space amplitudes to determine
this order. A single pole's weight can have a different order.

## Extract the formal pole series

```text
r.pair_bound_series(momenta, *, cutoff=None, fixed_cutoff=False, order=None, mesh=32, max_dimension=2048, tolerance=1e-07, relative_parity=None, relative_axis=0, flavor_exchange=None, probes=None)
```

```python
formal = full.pair_bound_series(path)
origin = formal[0]
pole, = origin.bound_states
residue = pole.weight("D")
print(pole.energy.coefficients)              # (5, 0, -0.25, 0, 0)
print(residue.order, residue.coefficients)   # 4 (0.25, 0, -0.0625, 0, 0)
print(pole.energy(1), residue(1))            # 4.75  0.1875
```

Here the only isolated line is the bound state. The continuum
weight series is therefore `integrated - residue`. Series arithmetic
retains the common known order. In a model with several isolated
lines, account for all of them and check for rejected candidates
before interpreting the remainder as continuum weight.

- `origin.poles` collects accepted poles from all bare-energy shells.
  The `status` values `bound`, `antibound` and `in_gap` mean below, above
  and in a gap of the scattering intervals for small positive $\lambda$.
  `origin.bound_states` selects just the first kind.
- Each pole carries one energy series and a summed weight for its
  `multiplicity` states. Use `probes=` to recombine saved amplitudes as
  in the [one-particle example](excitations.md#dynamical-structure-factor).
- `order` can shorten the series. `mesh` controls the continuum estimate.
  `tolerance` sets the numerical tests on the pole coefficients and
  exterior residual. The optional [parity and flavor projections](sectors.md#resolve-a-symmetry-channel)
  require an invariant subspace.

A **shell** collects states for the leading splitting problem. In this
Ising example the attraction is present at power zero, when the
continuum is the point $[6,6]$. Its finite width appears in the
[evaluated spectrum](#resolve-the-continuum). For diagnostics,
`origin["shells"]` retains the native `continuum`, `poles` and `rejected`
lists for each shell. Each raw pole reports `vector_order` and, with
probes, `amplitude_order` and `tensor_order`.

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
stored in each raw pole dictionary under `grown["shells"]`. These
checks reuse the saved expansion.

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
family = direct.isolated_pair_series()
isolated, = family[0].bound_states
print(isolated.energy.coefficients)           # (5, 0, -0.25, 0, 0)
print(isolated.weight("D").coefficients)      # (0.25, 0, -0.0625, 0, 0)
print(family[0].total_weight("D")(1))        # 0.1875
```

The pole agrees through fourth order with the full calculation at
all three momenta. If the family splits, `family[0].total_weight("D")`
sums all its poles at the first momentum. Each `pole.weight("D")`
gives that pole's share through its own known order.

This route can avoid solving a large pair sector. `direct.two_particle`
is `None`. For a different path rerun the direct request with the new
momenta. To obtain continuum intensities, use the full pair calculation.
Check [which sectors the reference separates](#which-calculation-do-i-need)
before choosing the bare energy.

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
field_pole, = leading.bound_states
print(leading["splitting_order"], shell["continuum"])  # 1, [[1, 3]]
print(field_pole.energy.coefficients)                 # (4, 0.75, 0, 0, 0)
print(field_pole.weight("D").order)                   # 3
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
r.pair_spectrum(momenta, *, solver='box', cutoff=None, at=1.0, order=None, mesh=None, max_dimension=None, frequencies=None, eta=None, probes=None, max_mesh=None, tolerance=None, find_poles=None, max_workspace_bytes=None)
```

At fixed total momentum the relative coordinate lives on an infinite
lattice. The default `solver="box"` requires a radius `cutoff` and solves
the resulting open problem. Its defaults are `mesh=32` and
`max_dimension=2048`. For the [projected Green function](#projected-green-function),
choose `solver="green"` and omit both `cutoff` and `max_dimension`.
You can switch solvers on the same saved result. The underlying linked-cluster series
describes the thermodynamic limit. A larger radius gives a denser
set of scattering levels. It leaves the expansion order unchanged.

```python
momenta = [[i / 128] for i in range(65)]
dispersion = full.pair_spectrum(momenta, cutoff=48, mesh=64)
for p in dispersion[::32]:
    bound, = p.bound_states
    print(p["q"], bound.energy, p["continuum"])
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
For a given momentum, `p.levels` contains the energy groups. With
probes, each group uses the native degeneracy test and carries one
summed weight. Without probes, only energies and diagnostics are
available. GLC then groups levels conservatively using a tolerance
of $10^{-11}(1+\max_i|E_i|)$ on the reported energies.

| Accessor | Levels included |
|---|---|
| `p.bound_states` | Resolved groups below the continuum. |
| `p.poles` | All resolved isolated groups, including antibound and in-gap poles. |
| `p.unresolved` | Exterior candidates that fail the isolation checks, and groups with conflicting classifications. |
| `p.continuum_weight("D")` | Weight of groups entirely inside the estimated scattering intervals. |
| `p.total_weight("D")` | Weight of all groups, including unresolved ones. |

An exterior level is a candidate. Use `level.candidates` to inspect
`edge_distance`, `cutoff_shift`, `leakage` and `residual` for its members.
A mixed group has one indivisible tensor, so its whole weight stays
unresolved. Check convergence before assigning a binding energy.

### From levels to a structure factor

```python
grid = [4.3 + i / 100 for i in range(311)]
width = 0.08
point, = full.pair_spectrum([[0]], at=1, order=4, cutoff=128, mesh=128,
                            frequencies=grid, eta=width)
intensity = point.spectrum("D")
scattering = point.spectrum("D", scattering_only=True)
print(point["response"]["sum_rule_residual"])
```

Supply `frequencies` and a positive `eta` together to obtain
`structure_factor`. For this single probe, `intensity` is the
diagonal entry at each frequency,

$$
S_D(q,\omega)=\sum_g W_g\,
\frac{\eta}{\pi[(\omega-E_g)^2+\eta^2]}.
$$

`scattering_only=True` broadens only continuum groups. This excludes
unresolved groups and all isolated poles, including their tails.
Both curves use the same grid and Lorentzian half width.

All momentum records still support dictionary access. The full complex
tensors, group indices and sum-rule check are in `point["response"]`.
If you saved an individual spectrum point as JSON, use
`glc.pairs.PairSpectrum(record)` on its decoded dictionary to recover
the same accessors. For a full calculation, use `glc.Result.load`
and call `pair_spectrum` at the momenta of interest. See the
[pair API reference](api.md#pair-results) for every point type and the
[guide to saved data](migration.md#reading-saved-pair-data) for series records.

The sum of the unbroadened group tensors should reproduce `total_tensor`.
`sum_rule_residual` checks this identity within the retained sector.
A finite grid misses some Lorentzian tails. Use `total_weight` and
`continuum_weight` for integrals. A small residual alone says nothing
about contributions from higher particle sectors.

### Check the resolution

```python
samples = []
for radius in (16, 32, 64, 128):
    p, = full.pair_spectrum([[0]], cutoff=radius, mesh=128,
                            frequencies=[6], eta=width)
    value, = p.spectrum("D")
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
`max_dimension` to bound its size. For a spin-½ model with $b$ sites per cell,
dimension $D$ and radius $R$, the box contains
$b[b(2R+1)^D-1]/2$ rows. On the chain above each extra unit of
radius adds one row. Doubling the radius in two dimensions roughly
quadruples the number of rows.

## Projected Green function

With NumPy installed, `solver="green"` finds isolated poles and broadened
spectra directly from `full`. This is useful when the relative
wavefunction extends far beyond the interaction. For the chain above the
solver uses two channels, one for the nearest-neighbor interaction and one
to exclude coincident flips.

```python
green, = full.pair_spectrum([[0]], solver="green", at=1, order=4,
                            frequencies=grid, eta=width)
print(green["channels"], green["mesh"], green["mesh_converged"])
if green["mesh_converged"]:
    bound, = green.bound_states
    print(bound.energy, bound.weight("D"), green.total_weight("D"))
    projected_intensity = green.spectrum("D")
```

The line has energy 4.75 and weight 0.1875. The full probe weight is
0.25. The broadened curve includes the line. Omit both `frequencies` and
`eta` to request poles alone, or set `find_poles=False` to compute just the
curve. The same `probes=` combinations as in the open-box calculation
are available. For an [experimental coupled calculation](experimental.md),
call `result.spectrum(momenta, solver="green")` to include single and pair
amplitudes coherently. The total tensor then includes both sectors.

Each `glc.pairs.projected_spectrum` point has
`point["algorithm"] == "pair_green"`. It provides no list of box levels,
integrated continuum weight or scattering-only curve. Use the default
box solver when you need those quantities.

### How it works

At the chosen order and coupling, diagonalize the one-particle hopping at
$Q/2+p$ and $Q/2-p$ on a periodic grid. Let $D$ contain their pair energy
sums and $F$ the overlaps with normalized unordered pairs on the interaction,
constraint and probe support. The projected free propagator is

$$
P(z)=F(z-D)^{-1}F^\dagger .
$$

Factor the interaction as $W J W^\dagger$ with both signs allowed in $J$.
Each forbidden on-block pair adds a coordinate column to $W$ and a zero
inverse coupling in the corresponding diagonal of $J$. This enforces
the exclusion exactly. Allowed double occupations retain their boson
normalization. In a gap the ordered eigenvalues of
$K(z)=J-W^\dagger P(z)W$ increase with energy. Their zero crossings give
the poles. The derivative of $K$ normalizes the residues, summed over
each degenerate group. A coupled result adds the conversion columns to
$W$ and the block $zI-H_{11}$ to $J$. The free propagation still uses
the asymptotic hopping. The retarded response uses $z=\omega+i\eta$
with no energy binning.

### Convergence and limits

* The mesh starts at `mesh=16` per axis and doubles. It must exceed twice
  the largest absolute cell offset in the evaluated hopping and relative
  pair support. The default `max_mesh` is 4096 in one dimension,
  256 in two and 64 in three, raised if needed to permit one doubling.
  An explicit limit must allow at least one doubling.
* `green["continuum"]` gives sampled intervals. `green["enclosure"]`
  expands them using hopping derivative bounds. A pole must be outside
  the enclosure and stable under refinement. Check `green.poles` for
  bound, antibound and in-gap groups and `green.unresolved` for uncertain
  candidates. A shallow pole can be missed on a coarse grid. Mesh
  agreement cannot rule out a state inside the continuum.
* The default `tolerance=1e-8` compares changes in energies and tensors
  to the tolerance times one plus the largest absolute entry of the
  corresponding quantity. The energy shift must also be smaller than
  a tenth of the separation from the enclosure. At the grid limit,
  `mesh_converged=False` flags incomplete convergence. Check the
  separate `green["response"]["mesh_converged"]` for the curve.
  Narrower widths generally need finer meshes. Vary the expansion
  order separately.
* The projected evaluation uses binary64 and rejects quadruple
  precision input. `max_workspace_bytes` defaults to 512 MiB for
  the estimated numerical arrays per momentum. The mesh cost grows as
  the number of grid points times the squared flavor count. Large
  interaction supports or many probes can make the projection expensive.
  Use `solver="box"` with a small cutoff for a direct cross-check.
  The cluster expansion and
  formal pole series are unchanged.

Earlier examples using `import glc.experimental as ex` can still call
the compatibility wrapper. It selects `solver="green"` on either result.

```text
ex.pair_green(result, momenta, *, at=1.0, order=None, mesh=16, max_mesh=None, tolerance=1e-08, frequencies=None, eta=None, probes=None, find_poles=True, max_workspace_bytes=536870912)
```

## Optional independent checks

### Solve the relative motion by hand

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
import math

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
