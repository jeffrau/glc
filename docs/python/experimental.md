# Coupled one- and two-particle spectra

[Python guide](../python-interface.md) · [Ordinary pair spectra](pairs.md) · [Runnable chain](../../examples/python/coupled.py)

For integrated moments over all excited states, see
[zero-temperature frequency moments](ground-moments.md).

**Experimental.** Use this calculation to explore how an excitation shares its
spectral weight with a two-particle continuum. The engine expands a single
Hermitian effective Hamiltonian and probe amplitudes in powers of $\lambda$.
It then evaluates the matrices at the requested coupling and diagonalizes
them together. You can change the coupling, momentum, order and relative
distance cutoff without solving the clusters again.

A physical overlap at $\lambda=1$ is precisely the situation of interest.
The calculation still needs a separated product reference at $\lambda=0$.
The final matrix includes single and pair states. Higher sectors contribute
virtually to its coefficients. The final diagonalization cannot describe
independent three-particle scattering channels.

For a two-dimensional test with a field sweep and a comparison to
24-site ED, see [the Kitaev spectra in a magnetic field](coupled-kitaev.md).

With `import glc.experimental as ex` the call is

```text
ex.coupled(calculation, *, threads=None, progress=None)
```

## A spin example

Take $S=1/2$, $n_i=1/2-S_i^z$, $X_i=2S_i^x$ and periodic translations along
a chain. In units of the unperturbed gap, use

$$
H(\lambda)=\sum_i n_i+\lambda\sum_i\left[
0.2(S_i^+S_{i+1}^-+S_i^-S_{i+1}^+)
+\frac{g}{2}(n_i X_{i+1}+X_i n_{i+1})\right].
$$

The spin input below drops the constant $1/2$ per site. Including the
physical transverse field cancels the linear terms on the polarized vacuum.
The reference field points along $z$.

```python
import glc

g = 0.05
m = glc.model(field=[-g, 0, 1])
a = m.add_spin(0.5)
bond = m.cell.bond(a, a, [1])
m.add_exchange(bond, [[0.4, 0, -g], [0, 0.4, 0], [-g, 0, 0]])
calc = glc.high_field(m, order=4, reference_fields=[[0, 0, 1]])
calc.add_dynamical_structure_factor({
    "x": glc.spin([2, 0, 0]),
    "pair": glc.bond_operator(bond, [[2, 0, 0], [0, -2, 0], [0, 0, 0]]),
})
result = glc.experimental.coupled(calc)
result.save("coupled-chain.json")
adjacent = (0, 0, (1, 0, 0))
print(result.conversion[adjacent, 0, (0, 0, 0)])

point, = result.spectrum([[0]], cutoff=128, frequencies=[1.38, 1.4, 1.42], eta=0.02)
print(point["continuum"])
print([matrix[0][0][0] for matrix in point["response"]["structure_factor"]])
```

Each endpoint converts to the adjacent pair with first-order amplitude
$g/2=0.025$. The third-order coefficient is $-3g^3/32$. At zero momentum
the two endpoint amplitudes add. At first order the single energy is
$1.4$ and the pair continuum extends from $1.2$ to $2.8$ at $\lambda=1$.

The [longer example](../../examples/python/coupled.py) uses equivalent
two-level matrices on the local-product route. It keeps the cancellation
inside each bond. Both pair probes create the same adjacent pair on the
exact polarized vacuum. After [installing GLC](getting-started.md), run the example
from the repository root.

```sh
python examples/python/coupled.py
```

To reproduce the figure, set `cutoff = 384` and `eta = 0.006` in the
script and uncomment the `plot(...)` call. This writes `spectrum.png`
using Matplotlib. With this grid and broadening the $X$ peak is near $1.3955$ at orders 4, 6 and 8.
The uncoupled control has a pole at $1.4$. The comparison uses the same
Lorentzian half width for both curves.

![Broadened zero-momentum chain response at order eight, with and without conversion](figures/coupled-chain.png)

## Ising references and auxiliary fields

Use the coordinates of the exchange tensors to specify the reference
axes. The Ising reference retains **all diagonal exchange** in those axes.
For a signed energy $t_i$ along each axis $\mathbf n_i$, the split is

$$
A=\sum_i t_i \mathbf n_i\cdot\mathbf S_i,\qquad
H_0=H_{\rm diag}-A,\qquad V=H-H_{\rm diag}+A .
$$

Use a scalar, a list in basis order or a mapping from site handles to
strengths. The physical Hamiltonian at $\lambda=1$ is unchanged. The
truncated results can depend on the shift. Omit it or set it to zero for
the unmodified Ising reference. Use the experimental entry point below.
Ordinary `calc.run()` has [different restrictions](references.md#ising-axes-and-a-longitudinal-shift).

For example, rotate a spin-half triangular Heisenberg antiferromagnet
into its $120^\circ$ frame and set $J=1$. The following computes the
three local spin components. They still need the inverse rotation for a
laboratory-frame structure factor.

```python
import math
import glc

s = math.sqrt(3) / 2
m = glc.model(glc.unit_cell([1, 0], [.5, s], coordinates="fractional"))
a = m.add_spin(.5)
for d, y in [([1, 0], s), ([0, 1], -s), ([-1, 1], s)]:
    m.add_exchange(a, a, d, [[-.5, 0, y], [0, 1, 0], [-y, 0, -.5]])
calc = glc.ising(m, axes={a: [0, 0, 1]}, order=2, auxiliary_field=.5)
calc.add_dynamical_structure_factor(glc.cartesian_spins(prefix=""))
r = glc.experimental.coupled(calc, threads=1)
point, = r.spectrum([[.2, .1]], cutoff=6, mesh=8)
print(r["auxiliary_field"], point["response"]["sum_rule_residual"])
```

At zero shift, one spin flip costs $1.5J$ and each occupied
nearest-neighbour bond lowers the energy by $0.5J$. A separated pair and
a flipped elementary triangle both cost $3J$. The calculation rejects this
degeneracy at second order. A uniform $t=0.5J$ moves these costs to $4J$
and $4.5J$, respectively. The engine checks each new support, including
occupied boundary sites, and stops on a resonance. It never chooses a
shift automatically.

Passing this check establishes that the expansion could be constructed
on those supports. At second order with $t=0.5J$, the joint matrix at the
physical coupling already has a negative eigenvalue near $-0.714J$ at
zero local momentum. Check positivity and sensitivity to the shift
before interpreting a line shape.

## Infinite cylinders

Build the [wrapped Hamiltonian](hamiltonians.md#infinite-cylinders)
before passing the calculation to `glc.experimental.coupled`. This lets the
linked clusters themselves wind around the cylinder. Convert each momentum
with `tube.momentum(q)`. The axial cutoff acts only on the separation of
the two particles along `tube.axis`. The circumference is already encoded
by the basis and its seam bonds.

For $b$ spin-half sites per axial cell the joint dimension is
$b+b(b-1)/2+b^2 R$. Only the last term depends on the axial cutoff.
A larger axial cell can fold several bands into each momentum sector.
A plane-wave probe selects the appropriate transverse mode, so compare
intensities summed over degeneracies. The lowest energy among all folded
levels can have zero weight. In particular, replacing an infinite plane
momentum mesh with a handful of transverse samples in postprocessing
would miss the effect of the wrap on the series itself.

## Working with a saved result

The [spin example](#a-spin-example) writes `coupled-chain.json` through
fourth order. Recombine its two probes coherently and compare successive
truncations at a fixed energy. To check orders 4, 6 and 8, first increase
the order of the chain calculation to 8.

```python
import glc

r = glc.experimental.CoupledResult.load("coupled-chain.json")
for n in (2, 3, 4):
    point, = r.spectrum([[0]], cutoff=384, order=n, at=1,
                        frequencies=[1.3955], eta=0.006,
                        probes={"sum": {"x": 1, "pair": 1}})
    print(n, point["response"]["structure_factor"][0][0][0][0])
```

- `coupled(calc, threads=None, progress=None)` copies the request and
  enables both sectors. Use `calc.add_two_particle(levels=...)` to choose
  local levels, or `particle_grading=...` for high-field spins. Ising
  counts spin deviations along the supplied axes. See
  [particle sectors](sectors.md). A grouped spin model can use
  `glc.local_product(..., blocks=...)`. Dynamic probes are optional.
- `result.spectrum(momenta, solver="green")` evaluates the joint
  [projected Green function](pairs.md#projected-green-function) with NumPy.
  Omit the box cutoff and check `point["mesh_converged"]` before interpreting
  isolated poles or broadened intensities. Both solvers take the same
  arguments as [pair_spectrum](pairs.md#resolve-the-continuum).
- The default `result.spectrum(momenta, cutoff=R)` uses `solver="box"` and
  returns one dictionary per fractional reciprocal momentum. The default
  order uses every saved power. The following box diagnostics apply to this solver.
- `cutoff` is the open radius in relative unit cells. It must contain all
  evaluated interaction, conversion and source support. `max_dimension`
  counts the singles and all pair rows. The even `mesh` estimates the
  independent two-particle continuum. See [box checks](pairs.md).
- `box_energies` includes all the levels. An isolated candidate outside
  the continuum can be predominantly single, pair or a mixture. A
  `bound` classification concerns isolation in this evaluated matrix.
- `point["response"]["groups"]` sums the weight
  tensor over each degenerate group. The ordered tensor uses
  $A_\alpha^* A_\beta$. `structure_factor` is indexed by frequency, row
  probe, column probe, then real or imaginary part. The normalization is
  per physical spin where known, otherwise per translation cell.
  Recombination acts on both source columns before taking products.
- `total_tensor_series` contains formal coefficients of the integrated
  tensor. `total_tensor` uses the evaluated amplitudes. The sum-rule
  residual compares the latter with the sum over the box eigenstates.
  It checks completeness within the retained space only.
- Save with `result.save(path)`. The file includes all kernels, amplitudes,
  the input and any grouped physical site map. Use the experimental loader
  shown above. The format is marked `coupled_v1` and can change.

## What the engine constructs

On a finite support let $P$ continue the combined singles and pairs and
let $|\Omega\rangle$ be the normalized dressed vacuum. A spin creation
operator $R_i$ means a unit step in the chosen grading. For a local
level it means $|\ell\rangle\langle 0|$. Center each operator by its vacuum
mean. The trial matrix $S$ consists of the columns
$\bar R_i|\Omega\rangle$ and $\bar R_i\bar R_j|\Omega\rangle$. Spin
doubles use two unit steps at the same site. Two local levels cannot
occupy the same block. The orthonormal columns are

$$
T=P S(S^\dagger P S)^{-1/2}.
$$

The engine forms $T^\dagger(H-E_0)T$ and $T^\dagger O_\alpha|\Omega\rangle$
in the same basis. For exact product vacua the bare trial columns suffice.
A second projection, continuing just the singles with their own centered
trials, yields $h$. The assembled Hamiltonian is

$$
K=\begin{pmatrix}
 B & G^\dagger\\
 G & \mathcal L(h)+W
\end{pmatrix}.
$$

| Python attribute | Quantity | Real-space key |
|---|---|---|
| `single_block` | $B$, the single part of the joint matrix | (row flavor, column flavor, displacement) |
| `conversion` | $G$, single to pair | (row pair, single flavor, displacement) |
| `asymptotic_hopping` | $h$, propagation of a distant partner | (row flavor, column flavor, displacement) |
| `interaction` | $W$, residual pair interaction | (row pair, column pair, displacement) |
| `single_amplitudes[name]` | single probe amplitude | (row flavor, component, displacement) |
| `pair_amplitudes[name]` | pair probe amplitude | (row pair, component, displacement) |

Values are complex coefficients from power zero through `result.order`.
Absent entries vanish through the known order. A pair has the form
`(a, b, relative)` with its first cell as anchor. Displacements are
column cell minus row anchor, padded to three integers. At momentum $q$
the phase is $\exp[2\pi i q\cdot(d+r_{\rm col}-r_{\rm row})]$ with pair
midpoints and the specified probe centers.

When a pair straddles two disconnected fragments, each excitation
propagates with $h$. Thus the finite pair block must have the independent
lift $\mathcal L(h)$ subtracted **before** linked subtraction. This lift
is restored once in the relative-coordinate solver. Substituting $B$
here leaves spectator contributions. Likewise, adding $G$ to the ordinary
separately dressed blocks would count some virtual processes twice.

### Ising boundaries

A perturbation cluster may have an occupied neighbour $f$ outside it.
The diagonal exchange changes the cluster energies when $f$ is occupied.
With one such excitation, retain the active vacuum and all active singles
together. The trial columns are the **unconditional** dressed vacuum on
the active sites and its centered one-step excitations. Project these
columns using the energies conditioned on $f$. The resulting matrix gives
$B_{ff}$, $G_{fi,f}$ and the conditional pair block. A separate scalar
continuation with $f$ occupied supplies the isolated energy for $h$.
Starting the trials from that conditional eigenstate would change the
conversion amplitudes.

One exterior site can join otherwise disconnected perturbations.
For example, if $i$ and $j$ both couple diagonally to $f$, the retained
single $f$ can mix the pairs $(f,i)$ and $(f,j)$. The enumeration includes
sets connected after adding **one common** exterior neighbour. With two
fixed exterior excitations, including a spin double, the only retained
active state is the vacuum. Its energy adds across disconnected active
components, so two different exterior neighbours cannot supply a further
connection. Dynamic probes include their own sites explicitly.

The ordinary boundary differences still apply to the
isolated hopping and two fixed excitations. The joint calculation uses
full active bases. Its conditional exterior calculations are still solved
separately for each embedding. Inspect
`r["coupled"]["one_frozen_solves"]` and `r["coupled"]["two_frozen_solves"]`
to see the extra work. Start at low order on well-connected lattices.

### Reusing spin clusters

On spin inputs, GLC can share a finite solve between embeddings whose
oriented interaction matrices, reference terms, local dimensions and
probe insertions match after permuting sites. This needs no point group.
The isolated hopping and joint single block have distinct coefficients.
Conversion has an unordered pair index on one side and a single index on
the other. GLC maps these indices and the source columns back to each
embedding before accumulating their real-space displacements.

For a high-field expansion through order `n`, a cluster of `n` perturbations
has no larger parent in the expansion. Its linked coefficients below
`n` vanish. A permutation preserving the terms and marked probe columns
also maps each proper subset to the corresponding subset on the other
embedding. GLC therefore performs subtraction and checks the lower
powers on the first such cluster, then caches only the order-`n` matrix
elements. Every embedding still contributes separately to the real-space
sum. Smaller clusters, probe-only jobs and Ising clusters use the full
finite result. In particular, Ising exterior corrections are evaluated
for each embedding.

Inspect `r["topological_graphs"]["pair"]` when enabled for the number of
solves, reused requests and estimated cache bytes. Use
`limits={"excitation_graphs": False}` to repeat the calculation without
reuse, or set `kernel_cache_bytes` in the limits to change the cache
budget (64 MiB by default). Exhausting it only prevents new entries.
With multiple threads, GLC automatically batches by the number of
outstanding solves. A cache hit still counts toward the workspace
budget and an explicit `worker_batch_size` still limits the total
number of queued placements. These controls concern finite spin
clusters. The local-product backend has its own graph handling.

## Checks and limits

- The [native test](../../tests/test_coupled.cpp) solves two disconnected
  interacting fragments together and independently through order six.
  It checks each block and both sets of probe amplitudes at every power.
  A second control compares the conditional kernels with an explicit
  spin-one neighbour through order six.
- The [Python controls](../../tests/test_coupled.py) include the analytic
  first-order chain resolvent, a fifth-order comparison against exact
  diagonalization of anisotropic three-spin cells with and without Ising
  shifts, two bonds sharing one fixed neighbour, the triangular resonance,
  a square lattice, spin doubles and grouped dimer triplets.
- Only floating-point `high_field`, `ising` and `local_product` interaction
  clusters with translations are supported. Use the full spin or block
  description. Symmetry reduction, sparse waves,
  isolated-pair mode and static insertions are unavailable here. The
  calculation uses full product supports and dense wave histories. Memory
  can grow rapidly with order. The normal state and workspace guards apply.
- On each solved support the engine rejects bare degeneracies across the
  vacuum, single, pair and excluded sectors, even some that a selection
  rule might protect. Separation of singles from pairs is needed to
  construct $h$. A successful finite-order calculation says nothing
  about separations first encountered on larger supports.
- Vary order and box radius independently. Increase the radius when
  decreasing `eta`. The finite box gives discrete poles. A smooth peak
  can reflect the chosen resolution. There is no built-in extraction of
  an intrinsic lifetime or guarantee of accuracy after the excitation
  enters the continuum. The plotted line shape concerns the evaluated,
  truncated Hamiltonian.
