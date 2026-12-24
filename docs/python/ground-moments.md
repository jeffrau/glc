# Zero-temperature frequency moments

[Python guide](../python-interface.md) · [Infinite-temperature moments](frequency-moments.md) · [References](references.md) · [Validation](#validation)

**Experimental.** Calculate a full-spectrum
moment such as $M_4(q,\lambda)$ as a series in the exchange anisotropy
$\lambda$. You can select any subset of frequency powers. The expansion
order controls how many coefficients you get for each one.

## A fourth moment through twelfth order

Take a spin-half chain with nearest-neighbour exchange
$S_i^zS_j^z+\lambda(S_i^xS_j^x+S_i^yS_j^y)$.
Use the two-site Néel cell and the transverse probe $S^x$. Momentum is
in reciprocal units of this cell. In units of the nearest-neighbour
spacing the phase difference between neighbours is $\pi q$.

```python
import glc
import glc.experimental as ex

m = glc.model()
a = m.add_spin(0.5, [0])
b = m.add_spin(0.5, [0.5])
m.add_exchange(a, b, [0], 1)
m.add_exchange(b, a, [1], 1)

calc = glc.ising(m, axes=[[0, 0, 1], [0, 0, -1]], order=12)
r = ex.frequency_moments(calc, {"x": glc.spin([1, 0, 0])}, powers=[4], threads=1)
m4 = r.frequency_moment("x", 4, momentum=[0.33])
print(m4.coefficients)
values = m4([0, 0.25, 0.5, 0.75, 1])
```

There are 13 coefficients. The first three are $0.25$,
$-0.2545207078751856$ and $0.75$. At $\lambda=0$ a single flipped spin
costs one unit of energy and has weight $1/4$. The last line evaluates
the truncated polynomial. Check its order dependence before drawing
conclusions at $\lambda=1$.

Save the result once to change momentum or examine a particular pair.
Here the separation is two whole unit cells, or four spin spacings.

```python
r.save("moments.json")
saved = ex.GroundMomentsResult.load("moments.json")
zero_q = saved.frequency_moment("x", 4, momentum=[0])
pair = saved.frequency_moment_at(("x", 0), 4, delta=[2])
```

## What is measured

For $H(\lambda)=H_0+\lambda V$, let $|0\rangle$ be its normalized
ground state. The ordered moment per cell is

$$
M_p^{AB}(q)=\frac{1}{N_{\rm cell}}\sum_{j\ne0}
\langle0|A_q^\dagger|j\rangle (E_j-E_0)^p \langle j|B_q|0\rangle .
$$

Use $A_q=\sum_{R,a} e^{2\pi i q\cdot(R+r_a)} A_{Ra}$, including the
positions of the components. All excitations contribute, including
states that cannot be assigned an isolated particle number. No frequency
grid, relative-distance cutoff or broadening enters this definition.
A finite list of moments does not specify a unique spectrum.

The moments are raw, with energy in the Hamiltonian's units and
$\hbar=1$. There is no division by $M_0$ or by a factorial. The
autocorrelation can have nonzero odd moments even for a Hermitian
probe. $M_0$ gives the connected equal-time structure factor. For
$p>0$ the elastic contribution vanishes.

## Inverse moments and a gap estimate

Use the same calculation and operators as above. Each negative power
weights every inelastic transition by an inverse power of its energy.

```python
r = ex.frequency_moments(calc, {"x": glc.spin("x")}, powers=[-1, -3])
m1 = r.frequency_moment("x", -1, momentum=[0])
m3 = r.frequency_moment("x", -3, momentum=[0])
gap_squared = m1 / m3
```

Here `gap_squared` is a quotient of Taylor series. It requires a nonzero
constant term in the denominator. At fixed coupling, for a Hermitian
uniform probe, the static susceptibility is $2M_{-1}$ and the coefficient
of $\omega^2$ in $\chi(i\omega)/2$ is $-M_{-3}$. For a general ordered
pair or a momentum where $q$ and $-q$ differ, keep the two spectral
orderings distinct when relating them to a response.

For an autocorrelation with transition weights $w_j$ and positive gaps
$\Delta_j$, the ratio is
$$
\frac{M_{-1}}{M_{-3}}=
\frac{\sum_j (w_j/\Delta_j^3)\,\Delta_j^2}{\sum_j w_j/\Delta_j^3}.
$$
This is an upper bound on the **lowest visible gap squared** for the
exact spectrum whenever the sums are finite and the denominator is
positive. It is exact for a single visible energy. Other transitions
can raise the estimate. A truncated or extrapolated series can violate
the bound, especially near a closing gap. A mode with zero probe
weight is invisible to this estimator.

## Calling conventions

```text
ex.frequency_moments(calculation, probes, *, powers, threads=None, progress=None)
r.frequency_moment(first, power, second=None, *, momentum=(0,), per='site')
r.frequency_moment_at(first, power, second=None, *, delta=(0,), connected=True)
r.save(path)
ex.GroundMomentsResult.load(path)
```

- Supply an unmeasured floating `glc.ising`, `glc.high_field` or
  `glc.local_product` calculation. The function solves it immediately
  and leaves the calculation unchanged. Independent reference fields
  and the Ising auxiliary field enter through the usual split into
  $H_0$ and $V$, including the counterterm.
- `probes` maps names to [operators](observables.md). Spin components,
  magnetic moments, onsite and bond operators, grouped spins, matrix
  sites, mixed spin and matrix models, and local operator products
  are supported. General local probes may be complex and non-Hermitian.
  The Hamiltonian must be Hermitian.
- `powers` is a nonempty sequence of distinct integers.
  For example, `powers=[0, 1, 4]` also gives the total inelastic
  weight and the first moment. The result stores only the requested
  powers. Inspect `r.powers`, `r.probes` and `r.order`.
- The first argument is conjugated. Supply a name, a physical spin
  selector such as `("x", a)`, a component index or a complex linear
  combination such as `{"x": 1, "y": 1j}`. After reloading, use the
  original site index in place of the handle.
- The Fourier sum returns a `glc.Series` for an autocorrelation or a
  `glc.ComplexSeries` when both probes are specified. The default
  divides by the physical spin count per cell. Use `per="cell"` for
  models without that count.
- The real-space method gives a `glc.ComplexSeries` for
  $\langle A_0^\dagger (H-E_0)^p B_R\rangle$ with no cell divisor.
  At $p=0$ it subtracts $\langle A_0\rangle^*\langle B_R\rangle$
  unless `connected=False`. Use a cell displacement for `delta`.

## General local example

The matrix `Q` sends the ground level to a normalized excited state
with gap $2-\lambda$. The excited levels coincide at $\lambda=0$.
The exact answer for $M_4$ is $(2-\lambda)^4$.

```python
levels = glc.model()
site = levels.add_local(
    [[0, 0, 0], [0, 2, 0], [0, 0, 2]],
    {"Q": [[0, 0, 0], [0, 0, 0], [1j, 0, 0]]},
    v=[[1, 0, 0], [0, 0, 0], [0, 0, 0]],
)
local = ex.frequency_moments(
    glc.local_product(levels, order=4),
    {"transition": glc.operator(site, "Q")}, powers=[0, 1, 4],
)
transition = local.frequency_moment("transition", 4, per="cell")
assert transition.coefficients == (16, -32, 24, -8, 1)
```

## Calculation and cost

On the ground state the nested commutator satisfies
$(\mathrm{ad}_H)^s B|0\rangle=(H-E_0)^s B|0\rangle$, where
$\mathrm{ad}_H B=[H,B]$. GLC expands the ground-state energy and
normalized wavefunction together on each cluster. It applies $H-E_0$
to each probe state by convolution of the series, discarding terms
above the requested Taylor order after each step. For $p=4$ it
contracts two second commutators. For $p=3$ it contracts a first
and a second commutator. For these nonnegative moments only the
ground-state solve uses energy denominators. Degeneracies among excited
states are allowed.

For $p<0$, first form $b=(1-|\psi\rangle\langle\psi|)B|\psi\rangle$
using the normalized ground-state series. Each inverse action solves
$(H-E)x=b$ subject to $\langle\psi|x\rangle=0$. Let $D_i$ be the bare
energy above the reference vacuum, with vacuum index zero. At order $n$
the excited components obey

$$
x_{n,i}=\frac{b_{n,i}-(Vx_{n-1})_i+\sum_{j=1}^n E_j x_{n-j,i}}{D_i},
\qquad i>0,\quad x_{-1}=0.
$$

The vacuum component is $x_{n,0}=-\sum_{j=1}^n\langle\psi_j|x_{n-j}\rangle$.
Simply setting it to zero would project against the bare vacuum and
corrupt higher orders. Reapply the solve to $x$ to obtain the next
inverse power. For $M_{-3}^{AB}$, contract the first inverse wave of $A$
with the second inverse wave of $B$. This needs two solves per probe.
The inverse of the bare excitation energy is diagonal. The projector
adds products of paths through the vacuum. Neither introduces an
extra perturbing bond, so the same two-insertion support bound applies.
Small $D_i$ amplify errors, and the stable-vacuum check still applies.

The support argument
includes configurations visited **between** the probes. An Ising
diagonal bond alone can connect the probe to the perturbation.
The site calculation keeps the diagonal energy of the frozen exterior.
The interaction calculation explicitly includes probe supports when
needed and subtracts subclusters with those same probes.

Example wall times on one worker for the chain above, including the
calculation and Python result construction, are shown below.

| Taylor order | Frequency powers | Largest state count | Time |
|---:|---|---:|---:|
| 6 | 4 | 119 | 0.004 s |
| 8 | 4 | 448 | 0.030 s |
| 10 | 4 | 1,663 | 0.22 s |
| 12 | 4 | 6,153 | 1.47 s |
| 12 | 0 through 4 | 6,153 | 5.30 s |

Both order-12 requests gave identical fourth moments. The largest
positive frequency power controls the number of repeated Hamiltonian
actions. The most negative power sets the number of inverse actions.
Mixed signs reuse the same two wave buffers and rebuild the source.
Each additional power costs contractions, and each additional probe
increases the number of ordered pairs. The growth with Taylor order,
coordination and local dimension can be much steeper.

`max_local_workspace_bytes` budgets the dense waves. The solver
processes probes in batches if needed. `max_support_workspace_bytes`
limits state discovery and sparse assembly. The reported
`peak_batch_dense_workspace_estimate` excludes retained cluster weights,
sparse storage and Python objects. It is not an RSS bound.

### Optional induced graphs

Choose `algorithm="abstract_graphs"` on the input calculation to reuse
finite solves across embeddings. The [graph method](abstract-graphs.md)
works with the same signed powers and real-space readers. For a Taylor
order $N$, a spin support needs at most $N+1$ vertices for onsite probes
and $N+2$ for bond probes after separating one-end contributions.
For general blocks, each of the two inserted operators can connect a
further block, giving up to $N+3$ vertices. These bounds must fit the
23-vertex catalogue. Inspect `result["abstract_graphs"]` for graph,
embedding and subtraction counts.

### Limitations

- A stable, nondegenerate reference vacuum is required on the finite
  supports. An Ising calculation can select a symmetry-broken branch
  through its frozen exterior. The series describes that branch.
- The method uses translations. Leave spatial symmetry reduction off.
  Rational arithmetic, rectangles, joint requests with other observables
  and particle-resolved spectra are outside this entry point.
- For site expansions the current enumeration limits allow Taylor orders
  up to 22 for onsite probes and 21 with two-site probes. Independent
  interaction expansions allow up to 20 with onsite probes. Explicit
  Ising interaction clusters and calculations with two-site markers
  reserve two positions and allow up to 18. Actual space and time
  requirements can be limiting much earlier.
- High powers can amplify rounding and overflow. A large raw moment
  need not give an accurate small difference between channels. Compare
  short prefixes with `limits={"compact_states": False}` where practical.
  The experimental API and saved representation may change.

## Validation

The [regression tests](../../tests/test_ground_moments.py) include
closed-form examples, full and compact state comparisons, both Ising
algorithms, displaced blocks and the following inventory checks.
The scope of each reference matters.

| Reference | Quantity tested | Scope |
|---|---|---|
| I006, Table II | Fourth-neighbour longitudinal, transverse and scalar correlations | 18 printed coefficients of the full zeroth moment through order 10 |
| DHF065, spin-one chain | $M_4=8t^2+6t^4+O(t^6)$ and lower moments | 14 checks from independent identities in the verification notes, including $M_0$ and $M_1$ through order 8 |
| HT116, Eq. (2.5) | Open-chain local even moments through power 12 | 42 free-chain coefficients after converting the susceptibility expansion to closed walks and using the polarized one-flip sector |
| DHF082, Eq. (49) | Momentum-dependent projected moments for both signs of the chiral interaction and zero | 975 coefficients reconstructed from the two-band Hamiltonian through power and order 4 |

The independent GLC-ED suite extracts the series from the finite
ground-state projector and the **entire excited complement** by
complex-coupling contour sampling. Across 22 seeded calculations it
checks 2,360 coefficients at powers 0 through 4 and 1,416 at powers
$-1,-2,-3$ for ordered probe pairs. The inverse check solves a dense
linear system at each contour node. The largest absolute differences
were $2.91\times10^{-15}$ and $3.68\times10^{-16}$ or less, respectively.
The checks go through Taylor order 4 for the spin and block cases and
order 6 for matrix and hybrid sites.

These tests establish agreement on the stated systems. Published
higher-order interacting zero-temperature moments remain a useful
independent target before promoting the interface.
