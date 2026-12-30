# Susceptibility, fluctuations and ground-state derivatives

[Observables](observables.md) · [Correlations](correlations.md) · [Python guide](../python-interface.md) · [Abstract graphs](abstract-graphs.md)

A field response asks how an expectation changes when you perturb the
Hamiltonian. An equal-time measurement asks for a product of operators
in the original state. GLC computes both directly. A single spin shows
where the two answers start to differ.

## One spin in a field

Consider independent spin halves with $H=-2S^z$ per cell. Use energy
units in which $\mu_B g=1$. The extra source for an operator $Q_i$ enters
as $-s_iQ_i$. For $L=\ln Z/N_s$, the thermal calls return

$$
\frac{\langle Q_i\rangle}{N_s}
=\frac{1}{\beta}\frac{\partial L}{\partial s_i},\qquad
\chi_{ij}=\frac{1}{\beta}
\frac{\partial^2 L}{\partial s_i\partial s_j}.
$$

The derivatives are taken at zero **extra** source, with the physical
field still present. The uniform susceptibility matrix is symmetric. Its entries
have units of the product of the two operators divided by energy.

```python
import glc

spin = glc.model(field=[0, 0, 2])
site = spin.add_spin(0.5)
xyz = glc.cartesian_spins(prefix="")
calc = glc.high_temperature(spin, order=6)
calc.add_observable(xyz)
calc.add_covariances(pairs=[dict(a=0, b=1, delta=[0])])
r = calc.run(threads=1)

chi_z = r.susceptibility("z")
chi_x = r.susceptibility("x")
var_z = r.variance("z")
var_x = r.variance("x")
print(chi_z.order, var_z.order)   # 5 6
print(chi_z.coefficients[1:4])   # (0.25, 0.0, -0.25)
print(chi_x.coefficients[1:4])   # (0.25, 0.0, -0.083333...)
```

For a field $h$ along $z$, $\langle S^z\rangle=\tfrac12\tanh(\beta h/2)$.
Differentiating along the field changes the polarization. A small
transverse field tilts its direction. At $h=2$ this gives

| Operator | Static susceptibility | Equal-time variance |
|---|---|---|
| $S^z$ | $\beta/(4\cosh^2\beta)$ | $1/(4\cosh^2\beta)$ |
| $S^x$ | $\tanh(\beta)/4$ | $1/4$ |

The longitudinal spin commutes with $H$, so $\chi_{zz}=\beta C_{zz}$.
For the transverse spin, $\chi_{xx}/\beta=1/4-\beta^2/12+\cdots$,
whereas $C_{xx}=1/4$ exactly. The thermal derivative contains an
imaginary-time integral. Only for a conserved probe can you generally
replace it by $\beta$ times the equal-time variance.

```python
print(chi_z.coefficients[1:])  # known through beta^4 after dividing by beta
print(var_z.coefficients[:5])
print(chi_x.coefficients[3], var_x.coefficients[2])  # -1/12, 0
```

The first two lines agree through the common order. The susceptibility
has no information about the fifth and sixth powers of the variance.
Use `variance` or `covariance` directly for a structure factor.

For numerical values on a temperature grid, [measure the same transverse
response with NLCE](nlce.md#summing-static-responses-across-temperatures).

## Selecting means and responses

`add_observable` on a thermal calculation requests every named mean and all
mutual susceptibilities. If you need just the means, use `add_expectation`.
To include one or two responses, request them by name before the run.

```python
import glc

paramagnet = glc.model(field=[0, 0, 2])
paramagnet.add_spin(0.5)
selected = glc.high_temperature(paramagnet, order=6)
selected.add_expectation(glc.cartesian_spins(prefix=""))
selected.add_susceptibility("z")
selected.add_susceptibility("x", "y")
response = selected.run()
assert response.expectation("z").coefficients[1] == 0.5
assert response.susceptibility("z").coefficients[1] == 0.25
assert response.susceptibility("y", "x").coefficients == (0,) * 6
```

```text
calc.add_expectation(name, op=...)
calc.add_susceptibility(first, second=None, *, spatial=False)
```

`add_expectation("z", op)` and a mapping of names both work. If you mix
the two registration methods, all pairs of `add_observable` sources remain
available. Pairs involving an `add_expectation` source must be requested
explicitly. Ask for each unordered pair once. Querying an unsaved pair,
including through a linear combination, raises an error. No extra
susceptibility calculation runs when reading a result.

This works for spin, matrix, block and classical high-temperature calculations
with floating or quad arithmetic and the default `field_order=2`. The means
and responses go through $\beta^{N-1}$ at thermal order $N$. Selection
does not affect the requested [equal-time products](#ordered-products).
A means-only run drops all second source derivatives. The quantum trace
then needs no derivative matrices. A classical expansion drops the unused
quadratic terms from the source polynomial.

## Static susceptibility at any momentum

For a spin-half Heisenberg antiferromagnet on the square lattice, use
one spin in the primitive cell. Register the source once and ask for
its spatial response. Add the equal-time measurement separately if you
also want the connected structure factor.

```python
square = glc.unit_cell([1, 0], [0, 1])
square.add_site([0, 0])
af = glc.model(square, spin=0.5)
af.add_exchange(glc.neighbours(square), 1)
scan = glc.high_temperature(af, order=6)
scan.add_expectation("z", glc.spin("z"))
scan.add_susceptibility("z", spatial=True)
scan.add_covariances()
sample = scan.run(threads=1)

q = [0.31, 0.17]
uniform = sample.susceptibility("z")
staggered = sample.susceptibility("z", momentum=[0.5, 0.5])
chi_q = sample.susceptibility("z", momentum=q)
s_q = sample.static_structure_factor("z", momentum=q)
assert uniform.coefficients[:3] == (0, 0.25, -0.25)
assert staggered.coefficients[:3] == (0, 0.25, 0.25)
assert chi_q.order == 5 and s_q.order == 6
```

```text
r.static_structure_factor(first, second=None, *, momentum=(0,), per='site')
```

Both readers accept arbitrary finite momenta in reciprocal lattice units.
After `save` and `glc.Result.load`, you can sample an entirely new path
from the stored displacements. The [basis phases](correlations.md#basis-phases)
include each spin position or bond centre. In a cell with several sites,
adding a reciprocal lattice vector can change the relative phases.

For Hermitian sources the static response per spin is

$$
\chi_{AB}(q)=\frac{1}{N_s}\int_0^\beta d\tau\,
\langle\delta A(-q,\tau)\,\delta B(q,0)\rangle .
$$

The structure factor uses the equal-time product at $\tau=0$. For
classical spins $\chi_{AB}(q)=\beta S_{AB}(q)$. Quantum spins generally
require the full integral, as in the [one-spin example](#one-spin-in-a-field).
The structure-factor reader returns the same connected data as
`variance` for one argument or `covariance` for two.

For a mixed response, register both sources and call
`calc.add_susceptibility("a", "b", spatial=True)` once. The reverse
pair is included. The spatial susceptibility matrix is Hermitian.
Diagonal entries are real series. Mixed entries at nonzero momentum
are complex series. Use `r.susceptibility_tensor(momentum=q)` after
requesting every pair in the desired tensor. A real linear combination
requires all the pairs that enter its expansion.

The spatial pass also supplies the uniform susceptibility, even if
`add_observable` had already requested it. Omitting `momentum` or
passing zero reads the ordinary real series, including on older results.
A nonzero momentum requires saved spatial data. Reading a susceptibility
never launches a solver.

Call `result.susceptibility_at(first, second, delta=[1])` to select a
real-space displacement. This translates the second operator by one
cell and returns the connected series without a site divisor.
For example, `result.susceptibility_at("x", delta=[1])` uses the named
source on both ends. Names, weighted combinations such as
`{"x": 2, "z": -1}` and individual sites all work on saved spatial results.
The [abstract graph solver](abstract-graphs.md#exact-spatial-rows-and-frequency-moments)
supports this option with floating and rational coefficients.

For ordinary high-temperature clusters use floating or quad arithmetic and
`field_order=2`. Quantum spins, general quantum sites, grouped spins and
classical spins share this interface. Spatial queries can cost substantially
more than uniform responses. At order $N$ the susceptibility needs
displacement weights through $\beta^{N-2}$ followed by a factor of $\beta$.
The structure factor needs weights through $\beta^N$ and can reach the
cluster limit earlier. Request only the measurements you need.

## Higher field derivatives

```text
r.field_derivative(name, order, *, per='site')
```

For one operator $Q$, set `field_order=K` to keep all source powers
through $s^K$ in $H-sQ$. The thermal order $N$ controls the highest
power of $\beta$. GLC evaluates the derivatives at $s=0$ in one
linked-cluster expansion. Any physical field already in $H$ stays fixed.

For example, a spin half with no physical field has
$L=\ln[2\cosh(\beta s/2)]$ for $Q=S^z$. Its fourth derivative at zero
is $-\beta^4/8$.

```python
import glc

model = glc.model()
model.add_spin(0.5)
calc = glc.high_temperature(model, order=8, field_order=4)
calc.add_observable("mz", glc.spin("z"))
result = calc.run()
d4 = result.field_derivative("mz", 4)
print(d4.coefficients[4])                     # -0.125
print((d4 / 24).coefficients[4])              # coefficient of s**4 in L
print((d4.shifted(-1) / 6).coefficients[3])   # coefficient of s**3 in M
```

In general, `result.field_derivative(name, k, per="site")` returns

$$
D_k=\left.\frac{1}{N_s}\frac{\partial^k\ln Z}{\partial s^k}\right|_{s=0}
$$

through $\beta^N$, including the factorial. The Taylor coefficient of
$s^k$ in $L$ is $D_k/k!$. The first two derivatives are $\beta$ times
the expectation and susceptibility. If $M(s)=M_0+\chi_1 s+\chi_2 s^2+
\chi_3 s^3+\cdots$, then $\chi_3=D_4/(6\beta)$. Odd derivatives can be
nonzero, for example in a physical field. The trace keeps all operator
orderings even when $[H,Q]\ne0$.

The default $K=2$ supports the usual response matrix. For $2<K\le N$,
supply one named observable. This can be a spin, moment, bond, or general
local operator supported by the selected backend. Mixed derivatives above
second order are unavailable. Use `per="cell"` for a matrix model with no
physical spin count. With rational arithmetic use
`d4.coefficients[n] / 24` to retain exact fractions.

Increasing $K$ admits more source supports and requires additional
matrix powers. The quadratic bridge and analytic path shortcuts are
disabled for these requests. Use the default if you only need the
linear response.

## Equal-time cumulants

Use `add_cumulants` for fluctuations of a sum $M$ of onsite operators.
For each name and positive integer $k$, the series returned by
`result.cumulant(name, k)` is

$$
C_k(\beta) = \left.\frac{1}{N_s}\frac{\partial^k}{\partial t^k}
\log \operatorname{Tr}\left[e^{tM} e^{-\beta H}\right]\right|_{t=0}.
$$

The logarithm removes disconnected parts before the division by the
number of spins. The derivative includes the factorial. The first
cumulant is the mean per spin and the second is the variance per spin.
For a distribution symmetric about zero, the fourth and sixth connected
moments of the total $M$ are $\langle M^4\rangle-3\langle M^2\rangle^2$
and $\langle M^6\rangle-15\langle M^4\rangle\langle M^2\rangle
+30\langle M^2\rangle^3$. GLC also includes all odd moments needed
when that symmetry is absent.

```python
import glc

model = glc.model(field=[0, 0, 2])
model.add_spin(0.5)
calc = glc.high_temperature(model, order=8)
calc.add_cumulants({"x": glc.spin("x"), "z": glc.spin("z")}, orders=[2, 4, 6])
result = calc.run()
cx6 = result.cumulant("x", 6)
cz4 = result.cumulant("z", 4, per="cell")
print(cx6.coefficients[0])                    # 0.25
print(cz4.coefficients[0])                    # -0.125
```

In this example $S^x$ has equal probabilities for both outcomes at every
temperature. Its sixth cumulant stays at $1/4$ even though the transverse
field response changes with temperature. The identity
$D_k=\beta^k C_k$ for the field derivatives above holds when $[H,M]=0$.
For general probes the separate exponentials in the equal-time trace
are essential.

* Each name selects one translated sum at zero momentum. Use `spin`,
  `moment` (including local $g$ and $\mu_B$), site weights or Hermitian
  `onsite` matrices. Each sum has its own cumulants. Mixed derivatives
  between names and bond probes are outside this interface.
* Choose distinct cumulant orders 1 through 32 independently of
  `field_order`. Each result uses the full requested thermal order
  (2 through 19, subject to resources). Ordinary quantum spin models
  support floating arithmetic and optional `arithmetic="quad"`.
  When subtracting nearly equal quad values, use the saved decimal
  coefficients from `result.to_decimal_dict()["series"]`. For example,
  `cumulant_0_6_per_site` holds the sixth cumulant of the first probe.
* The solver enumerates connected induced site sets through $N+1$ sites
  for thermal order $N$. Graph reuse checks the onsite Hamiltonians,
  oriented exchanges and all probes. It works independently of spatial
  symmetry settings. `limits={"thermal_graphs": False}` keeps translated
  placements separate. Requesting other response families can also
  trigger their own cluster calculations.
* The usual `max_clusters`, `max_states`, `max_support_workspace_bytes`
  and `max_local_workspace_bytes` limits apply. Dense finite traces grow
  quickly with spin and cluster size. At $N+1$ sites the leading weight
  uses each edge of a spanning tree exactly once. For $N\le 10$ on
  sufficiently sparse graphs GLC sums these trees, integrating the
  relative insertion times to preserve operator ordering. Set
  `limits={"selection_rules": False}` to use full traces on this layer
  too. Inspect `result["thermal_cumulants"]` for placement counts, graph
  counts, finite trace sizes and tree statistics.

## Ordered products

The equal-time tensor uses $\langle A^\dagger B\rangle_c$, with the
product of the means subtracted. At zero momentum each operator is summed
over the lattice. The divisor is the number of spins or cells. The
matrix is Hermitian and an off-diagonal entry can be imaginary.

```text
calc.add_covariances(*, momenta=None, pairs=None)
calc.add_cumulants(probes, *, orders)
r.cumulant(name, order, *, per='site')
r.susceptibility_at(first, second=None, *, delta=(0,))
calc.add_static_structure_factor(probes, *, momenta=None, pairs=None)
r.variance(name, *, momentum=(0,), per='site')
r.covariance(first, second, *, momentum=(0,), per='site')
r.covariance_tensor(names=None, *, momentum=(0,), per='site')
```

The single-site identity $S^x S^y=iS^z/2$ gives
$C_{xy}=i\tanh(\beta)/4$ in this example. Interchanging $x$ and $y$
reverses the sign. Symmetrizing would discard this information.

```python
xy = r.covariance("x", "y")
yx = r.covariance("y", "x")
print(xy.coefficients[1], yx.coefficients[1])  # 0.25j, -0.25j
print(xy.imag.coefficients[:4])
print(r.susceptibility("x", "y").coefficients)

plus = {"x": 1, "y": 1j}
minus = {"x": 1, "y": -1j}
circular = r.covariance_tensor([plus, minus])
print(r.variance(plus).coefficients[:2])       # (0.5, -0.5)
print(r.variance(minus).coefficients[:2])      # (0.5,  0.5)
```

`covariance` returns a `ComplexSeries`. Its `real` and `imag` parts are
ordinary `Series`. `covariance_tensor` returns rows of `ComplexSeries` in
the requested order. With no argument it uses all saved equal-time
channels. `variance` returns the real diagonal as a `Series`.

For $A=\sum_i u_iO_i$ and $B=\sum_j v_jO_j$ the contraction is
$\sum_{ij}u_i^* C_{ij} v_j$. Thus `variance(plus)` measures the connected
$S^-S^+$ product. Here both transverse means vanish, so this reduces to
$1/2-\langle S^z\rangle$. The mixed static susceptibility
$\chi_{xy}$ vanishes. The [source combinations](observables.md#source-names-and-combinations)
take real coefficients only.

### Thermal spatial reuse

For ordinary thermal spin and local calculations, enable `symmetry=` when
constructing `glc.high_temperature`. GLC checks how each operator
transforms before sharing a finite trace. It still enumerates the
translated placements needed for real-space rows. The same
optional `max_clusters` cap applies to them. With no count cap, the
[support memory budget](performance.md#diagnose-a-stopped-calculation) still applies.

Inspect `r["static_calculation"]`, `r["spatial_susceptibilities"]`,
`r["quantum_fisher_information"]` or, for example,
`r["thermal_frequency_moments"]["calculations"]["2"]` for the second
frequency moment. For a nonempty ordinary spatial calculation,
`placements` counts the surviving marked clusters, `finite_solves` counts
actual finite matrix solves, and `symmetry_hits` counts weights obtained
by transforming an earlier result. `graph_hits` includes `batch_hits`
for identical graphs in the same batch. Some placements use analytic
weights, so the three main counts need not sum to `placements`.

Use `limits={"thermal_orbits": False}` to keep graph matching while
disabling spatial reuse by symmetry. This also disables thermodynamic
orbits. Use `limits={"kernel_cache_bytes": 0}` to disable both forms of
reuse for the spatial pass. [Check the symmetry action](performance.md#check-the-symmetry-action)
before comparing solve counts.

## When does a query start a calculation?

- `add_observable` requests expectations and, for a thermal calculation,
  their source derivatives. Reading them or changing their real linear
  combination uses saved coefficients.
- `add_covariances()` requests equal-time data for all named
  thermal sources on supported backends during `run()`. Add at least one source first.
- `add_static_structure_factor(probes)` requests equal-time data for the
  explicit mapping instead. Use this if you need only correlations, want
  a different selection, or are working at zero temperature. It does not
  request source derivatives.
- Choose one equal-time route. An explicit set defines all available
  equal-time channels. Names used only for source derivatives do not
  extend that set.

On a **live floating high-temperature series result** with named sources and no equal-time
data, the first valid named covariance query can solve clusters again.
This also applies to measurements built from the same correlations, such
as a variance, a real-space pair or a second moment. The additional pass
uses the original run settings, includes all the named sources and caches
the result. For a calculation with many sources it can be cheaper to
request a small explicit set in advance.

```python
deferred = glc.high_temperature(spin, order=6)
deferred.add_observable(xyz)
live = deferred.run(threads=1)
print("static_structure" in live)           # False
print(live.describe())                      # metadata only
first = live.variance("x")                  # one extra pass
print(live["static_structure"]["channels"])  # x, y, z
later = live.covariance("x", "y", momentum=[0.25])
```

The last line uses the saved real-space coefficients. A result loaded
with `glc.Result.load` never repeats the cluster expansion. Save **after**
a deferred measurement to keep those data. If the file lacks them, rerun the
calculation with an equal-time request. Rational and zero-temperature
results have no deferred equal-time pass.

```python
live.save("spin-response.json")
saved = glc.Result.load("spin-response.json")
print(saved.covariance("x", "y", momentum=[0.5]).coefficients[1])  # 0.25j
```

Here the spins are independent. The only connected contribution is on
one site, so the result is the same at every momentum. The alternating
chain in [the next example](correlations.md#basis-phases) has a nontrivial
momentum dependence.

## Checking thermal precision

Increasing the requested order should preserve coefficients already known,
up to rounding. To check a calculation, compare the overlapping powers at
two consecutive orders. A second check adds a constant times the identity
to each onsite Hamiltonian. Only the linear coefficient of $\log Z$ changes.

GLC checks for symmetry-forced zeros when it prepares the Hamiltonian
and probes. For example, time reversal can force every odd field
derivative of the free energy to vanish while leaving the susceptibility
finite. GLC checks the local matrices exactly, so a tiny field that breaks
the symmetry still contributes. For means and field derivatives, a
site-preserving symmetry supplied through `symmetry=` can also establish
zeros when its matrix permutes basis states with phases $1,-1,i,-i$.
An operation that exchanges sites cannot by itself prove a zero on
each cluster. The automatic reversal checks also apply to ordered
covariances, which can retain a purely imaginary part under time reversal.

Floating spin and local calculations compensate trace sums and clear
coefficients that cannot occur on a selected graph. Both are automatic.
To isolate roundoff, repeat a small calculation with
`limits={"thermal_compensated_sums": False}` or
`limits={"thermal_order_bound_zeros": False}`, changing one setting at a time.

For a single spin source at zero field, GLC can combine smaller
susceptibilities across exchange bridges.
This uses the source derivative itself and applies to eligible staggered
as well as uniform probes. Inspect `result["bridge_response_kernels"]`
and `result["finite_traces"]` for the reduction. For a small independent
check, set `limits={"thermal_bridge_responses": False}` in
`glc.high_temperature`. This preserves the other trace optimizations.

## Ground-state derivatives

At zero temperature, attach a derivative to the calculation at a fixed
reference. Specify the Hamiltonian through second order in an external
parameter $h$,

$$
H(\lambda,h)=H_0+\lambda V+h\lambda^p A+
\tfrac12 h^2\lambda^q B.
$$

```text
calc.add_static_response(op=None, *, kind='field', contact=None, wavevector=None, a_power=0, b_power=0, gap=False, method='auto')
r.static_response(*, per='site')
```

`op` specifies $A$ and `contact` specifies $B$. Supply at least one.
The powers `a_power` and `b_power` are independently 0 or 1. A term in
$H_0$ usually has power zero. A derivative of an exchange multiplied by
$\lambda$ has power one. The solver includes two linear insertions for
the second derivative and one insertion of the contact term.

For floating or quad Ising calculations, omitting `algorithm` lets the
static pass choose its own supports. Read
`result["static_calculation"]["algorithm"]` to see which it used.
Induced sites work for a cell-periodic field that changes at most one
endpoint of each bond in the local spin basis. Opposite weights on two
sites of the same cell qualify. A sign alternating **between** cells, a
linear source that changes both endpoints, or several equal-time channels
require interaction clusters. Disabling site graphs or requiring a strict
site certificate also excludes the static site calculation. An explicit
`algorithm="sites"` or `"clusters"` applies to both passes, including on a
request that also computes hopping. Unsupported forced choices raise an
error.

With `algorithm="abstract_graphs"` and a linear source, `method="auto"`
uses the [inverse moment](abstract-graphs.md#zero-temperature-expansions)
for the curvature. Set `method="direct"` to differentiate the ground
energy or `method="inverse_moment"` to require the moment calculation.
The latter requires a linear source and abstract graphs. Contact-only
requests and ordinary expansions use direct derivatives. The separate
`gap=True` and `algorithm="inverse_response"` calculations require
`method="auto"`. Read `result["static_calculation"]["method"]` for the
method used in new results. A resource limit or an unsupported selection
raises an error.

**Sign convention.** Here the linear term is $+hA$. For the physical
coupling $-hM$ choose $A=-M$ if the first derivative is needed.
Reversing $A$ changes the first derivative and leaves the curvature
unchanged. GLC does not infer the contact term from $A$.

| `kind` | Series keys per spin | Definition at $h=0$ |
|---|---|---|
| `"derivative"` | `energy_derivative_per_site` and `energy_second_derivative_per_site` | $E'/N_s$ and $E''/N_s$ |
| `"field"` | Both derivatives and `susceptibility_per_site` | $\chi=-E''/N_s$ |
| `"twist"` | Both derivatives and `stiffness_per_site` | $\rho=E''/N_s$ |

Attach one static response per calculation. Read it with
`s = r.static_response()` per physical spin or `s = r.static_response(per="cell")`
per translation cell. Both `s.energy_derivative` and
`s.energy_second_derivative` are series. The source kind `s.kind` determines
whether `s.susceptibility` (field) or `s.stiffness` (twist) is available.
Each accessor reads the stored series with its original sign and order.
The keys above remain available through `r.series(key)`, with `_per_cell`
for cell totals. Use `r.susceptibility(name)` for thermal source channels.

### A field and a rotation of the same spin

For the independent spin, $H_0=-2S^z$ and $V=0$. An additional transverse
field gives $E(h)=-\sqrt{4+h^2}/2$, hence $\chi_{xx}=1/4$ at zero
temperature. A longitudinal field gives $E'(0)=-1/2$.

```python
transverse = glc.high_field(spin, order=3)
transverse.add_static_response(glc.spin([-1, 0, 0]))
field_result = transverse.run(threads=1)
chi_zero = field_result.static_response().susceptibility
print(chi_zero.coefficients)                # (0.25, 0, 0, 0)

longitudinal = glc.high_field(spin, order=3)
longitudinal.add_static_response(glc.spin([0, 0, -1]), kind="derivative")
slope = longitudinal.run(threads=1).static_response().energy_derivative
print(slope.coefficients[0])                # -0.5
```

Now rotate the field by an angle $\theta$ at fixed magnitude. A useful
test of the twist convention interpolates between the original and
rotated field,

$$
H(\lambda,\theta)=-2S^z+
\lambda[-2\sin\theta\,S^x+2(1-\cos\theta)S^z].
$$

Both $A=-2S^x$ and $B=2S^z$ carry one power of $\lambda$.

```python
rotation = glc.high_field(spin, order=3)
rotation.add_static_response(glc.spin([-2, 0, 0]), kind="twist",
                             contact=glc.spin([0, 0, 2]), a_power=1, b_power=1)
curvature = rotation.run(threads=1).static_response().stiffness
print(curvature.coefficients)               # (0, 1, -1, 0)
```

The contact term contributes $+\lambda$ and the two transverse insertions
give $-\lambda^2$. The curvature vanishes at $\lambda=1$, as required
for a free rotation of the physical field. Omitting the contact term
would predict a nonzero cost. For a lattice twist, specify the derivative
of each affected exchange tensor and any geometric factors appropriate
to the chosen angle or gradient.

### A modulated source on dimers

`wavevector` multiplies the linear insertion in cell $R$ by
$\exp(2\pi i\,\mathbf q\cdot R)$. For the ordinary algorithms, use integer
or half-integer components so the sign is real. The direct
[abstract graph response](abstract-graphs.md#zero-temperature-expansions)
also accepts arbitrary real cell wavevectors for onsite probes on
unshifted blocks. A bond uses the translated cell of
the first supplied endpoint. Set the signs **within** a cell with
weights. The contact term stays uniform.

```python
cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([0.5])
m = glc.model(cell, spin=0.5)
m.add_exchange(a, b, [0], 1)
m.add_exchange(b, a, [1], 0.2)
dimers = glc.local_product(m, blocks=[[a, b]], order=3)
dimers.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[0.5])
response = dimers.run(threads=1)
chi_dimer = response.static_response().susceptibility
print(chi_dimer.coefficients)               # (1, -0.2, 0.015, -0.0005)
```

The source is $\sum_R(-1)^R(S_{Ra}^z-S_{Rb}^z)$. At $\lambda=0$ the
strong bond forms a singlet. The difference operator connects it to
the zero-component triplet with unit matrix element and gap 1.
The susceptibility is $2/1$ per dimer and 1 per spin. At finite
$\lambda$, the perturbation is the 0.2 intercell exchange.

For a general momentum, use the [equal-time Fourier tensor](correlations.md#basis-phases)
when that is the desired observable. Its momentum argument includes the
physical basis positions and does not have the commensurability restriction
of a real static derivative.

### Susceptibility and a selected gap from inverse response

For a single block per translation cell, `algorithm="inverse_response"`
can compute a static field response and follow the excitation visible
in that field at the same momentum. The default `local_product` algorithm
remains `"clusters"`. To use induced graph enumeration for a selected
pole, set `algorithm="abstract_graphs"` and request `gap=True` with
the same restrictions. Without `gap=True` this uses the direct field
response. An unsupported inverse response raises an error.

Here each vertical bond is a singlet dimer at zero coupling. The source
is staggered between cells and changes sign between the two layers.

```python
import glc

bilayer = glc.model(glc.unit_cell([1, 0], [0, 1]))
a, b = [bilayer.add_spin(0.5, [0, 0]) for _ in range(2)]
bilayer.add_exchange(a, b, [0, 0], 1)
for site in (a, b):
    bilayer.add_exchange(site, site, [1, 0], 1)
    bilayer.add_exchange(site, site, [0, 1], 1)

calc = glc.local_product(bilayer, blocks=[[a, b]], order=5,
                         algorithm="inverse_response")
odd = glc.spin("z", weights=[1, -1])
calc.add_static_response(odd, wavevector=[0.5, 0.5], gap=True)
result = calc.run(threads=1)
response = result.static_response()
assert response.susceptibility.coefficients[:4] == (1, 4, 13, 39.5)
assert response.gap.coefficients[:4] == (1, -2, 0, -1.5)
```

`result.energy` and `result.energy_per_cell` remain available. For
matrix sites without a physical spin count use `static_response(per="cell")`.
The per-cell response counts both spins on a dimer. The gap always
has units of energy. The probe selects the branch. A lower energy
excitation in a different symmetry sector can be invisible to it.

Omit `gap=True` for the static measurement alone. A request for the gap
also solves the frequency-dependent problem as a series. The solver
inverts the full matrix of responses between blocks on each finite
graph before projecting onto the signs of the source. At zero frequency
it inverts the linked result to recover the susceptibility. At the bare
excitation energy it follows a simple zero of the inverse response.
This retains virtual transitions through the other states of each
cluster. For full bands and real-space hopping use the default algorithm
and [add_excitations](excitations.md).

**When the backend applies**

* Use floating arithmetic, one block of 2 to 16 levels per cell, a
  unique local ground state, and interblock perturbations only. The
  local Hamiltonian must be diagonal in the supplied basis or in the
  even and odd combinations of mirror pairs of basis states. This
  includes singlet dimers and diagonal local matrix models.
* Request only `add_static_response` with one Hermitian onsite field,
  zero source power and no contact. Use integer or half-integer components
  in reciprocal lattice units. In the local energy basis the field must
  have just one transition between the vacuum and an excited level,
  with real or purely imaginary amplitude.
* GLC tests the assembled bonds for a real representation and conserved
  signs of the local levels. Each end of every interaction must be odd
  under some conserved sign. The part in the probe's symmetry channel
  must couple that transition directly to itself. These conditions let
  GLC drop singly used bridges beyond the isolated bond. For the gap,
  the selected level must also be isolated within its channel and
  below twice the smallest local excitation energy at zero coupling.
  This test concerns the series origin. It cannot rule out a later
  crossing or decay at finite coupling.
* Omit spatial and internal symmetry options. Graph reuse accounts
  for bond direction, coupling and source signs automatically.
  `limits={"local_graphs": False}` disables that reuse and
  `limits={"selection_rules": False}` disables bridge pruning for
  small controls. Both still require the channel checks.

The resource limits apply to intermediate supports (`max_clusters`),
the largest conserved sector (`max_states`), graph and product indices
(`max_support_workspace_bytes`) and the combined wave histories of
all retained graphs (`max_local_workspace_bytes`). The product index
covers the whole finite basis even when a sector is small.
`result["cluster_count"]` counts retained translated supports,
`result["inverse_response"]["topologies"]` counts graph groups and
`result["static_calculation"]["finite_solves"]` counts groups with
nonzero net weight after subcluster subtraction.
