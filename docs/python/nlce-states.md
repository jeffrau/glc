# Quenches, dephasing and spatial entanglement

[Python guide](../python-interface.md) · [Cluster schemes and limits](nlce.md) · [Perturbative Rényi entropy](renyi.md)

These measurements use the same cluster geometry and linked subtraction
as `glc.nlce`. Quenches and diagonal ensembles start from pure product
states on open clusters. Spatial cuts measure Rényi entropy in a unique
ground state or [logarithmic negativity](#thermal-logarithmic-negativity)
in the Gibbs state. Each calculation supplies numerical increments and
partial sums by cluster order.

## Quench from a product state

Take the spin-half chain with $H=-\sum_i Z_i Z_{i+1}-h\sum_i X_i$ in
Pauli units, $h=1$ and $\hbar=1$. Prepare all spins along $+z$.
The exchange and field below account for $S^\mu=\sigma^\mu/2$.

```python
import glc

chain = glc.model(field=[2, 0, 0])
s = chain.add_spin(.5)
link = chain.add_exchange(s, s, [1], [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
initial = glc.spin_product([0, 0, 1])
times = [0, .25, .5, 1]
calc = glc.quench_nlce(chain, initial=initial, times=times, order=8,
                       expansion=glc.rectangles(), solver="krylov")
calc.add_expectation("X", glc.spin([2, 0, 0]))
calc.add_expectation("ZZ", glc.bond_operator(link.bond, [[0, 0, 0], [0, 0, 0], [0, 0, 4]]))
print(calc.plan())
quench = calc.run()
print(quench.expectation("X").at_order(8))
print(quench.energy.at_order(8))
```

Here `energy` should remain $-1$ per spin through the time grid at
every order from two onwards. The first order contains only isolated
sites. Compare consecutive cluster orders at each time. The interval
over which the curves agree can shrink as the model parameters change.

```text
glc.spin_product(direction)
glc.product_state(kets)
glc.quench_nlce(model, *, initial, times, order, expansion=None, limits=None, backend=None, solver='ed', krylov_dimension=None, tolerance=None, max_steps=None, arithmetic=None)
```

- `spin_product` takes one nonzero three-vector for all spins or a list
  of directions in physical spin order, including block constituents in
  their declared order. Each spin starts with maximum projection along
  its normalized direction. To break a primitive translation, use a
  model cell containing the whole initial pattern.
- `product_state` takes one normalized complex vector per **model site**.
  Use the original basis of a matrix site or descending $S^z$ for a spin.
  Within a spin block the first constituent index varies fastest. For
  example, `glc.product_state([[1, 0], [0, 1]])` prepares two spin-half
  sites. A single block can start entangled internally.
- `times` accepts a scalar or a nonempty sequence. The output preserves
  negative times, duplicates and input order. Each cluster uses the same
  physical time in reciprocal energy units.
- Use `add_expectation` for Hermitian onsite and bond observables.
  `expectation(name)` and `energy` divide by the physical spin count in
  the translation cell. Use `expectation(name, per="cell")` and
  `energy_per_cell` for matrix models without a physical spin count.
  A bond sum uses the actual links inside each cluster. A declared
  zero-strength link can change which clusters appear in a site or bond
  expansion. Rectangles are determined by the cell dimensions alone.

For every cluster $c$, GLC computes the extensive expectation

$$
P_c(t)=\langle\psi_c(0)|e^{iH_ct}O_c e^{-iH_ct}|\psi_c(0)\rangle .
$$

It subtracts all embedded child weights at the **same** $t$ and adds
the resulting weight with its lattice multiplicity. With `solver="ed"`,
GLC restores the amplitudes from every symmetry sector to a common
product basis before applying the observable. Dropping coherences
between sectors would, for example, erase transverse magnetization in
a longitudinal field. A diagonal Hamiltonian uses its product basis
implicitly.

### Matrix-free propagation

Choose `solver="krylov"` to apply the local terms directly. For a cluster
of dimension $D$ the main storage is $O(Dm+m^2)$ with at most
`krylov_dimension` vectors ($m=32$ by default). Dense evolution normally
retains a $D$ by $D$ eigenbasis. Both paths apply each observable through
its local actions. Use `calc.plan()` to compare workspace estimates before
running large clusters.

Each time window uses a Hermitian Lanczos projection with two passes of
reorthogonalization. The same small tridiagonal eigensystem supplies all
samples in the window. Forward and backward propagation start independently
at zero. For a window of length $s$, an exact-arithmetic upper bound on
the truncation error is

$$
\frac{|s|^m}{m!}\prod_{j=1}^m b_j,
$$

where $b_1,\ldots,b_{m-1}$ are the successive off-diagonal entries and
$b_m$ is the final residual norm. This follows by bounding the flux from
one Krylov vector into the remaining tail, integrating once per link and
once more for the final residual. The solver can also use $|s| b_m$.
The default `tolerance=1e-12` targets the **finite-cluster state vector**.
Each window receives a share proportional to its duration, with half
reserved for the measured reorthogonalization corrections. Floating-point
roundoff and amplification by cluster subtraction remain separate errors.
Check convergence in the tolerance, Krylov dimension and cluster order.

A failed error or normalization check stops the solve. `max_steps` defaults
to 10000 windows per placement across both directions. Inspect
`quench["krylov"]` for the largest vector count and window count used.

## Diagonal ensemble

```text
glc.diagonal_ensemble_nlce(model, *, initial, order, expansion=None, limits=None, backend=None, energy_tolerance=None, arithmetic=None)
```

```python
dephase = glc.diagonal_ensemble_nlce(chain, initial=initial, order=7,
                                    expansion=glc.rectangles())
dephase.add_expectation("X", glc.spin([2, 0, 0]))
ensemble = dephase.run()
print(ensemble.expectation("X").at_order(7))
print(ensemble["dephasing"])
```

The diagonal ensemble gives the **infinite-time average after a quench**.
For each finite cluster, GLC diagonalizes the final Hamiltonian. Terms
connecting different energies oscillate and average to zero. Coherences
between states with the same energy survive. The initial state determines
the weights through its overlaps with the energy eigenspaces.

GLC averages the observable on each cluster first, then subtracts the
weights of its subclusters. In the chain example, order seven includes
intervals of up to seven sites. Each order gives one value, with
`times=None`. Check convergence in cluster size separately. Averaging
finite clusters first can give a different result from taking the
infinite-chain limit before the time average.

For every distinct energy $E$, form the **unnormalized** vector
$|\phi_E\rangle=P_E|\psi(0)\rangle$, using the projector onto the whole
energy eigenspace across all symmetry sectors. Sum
$\langle\phi_E|O|\phi_E\rangle$ over $E$. The vector norm already includes
the probability of that energy. This prescription retains a polarized
state within a degenerate spin multiplet under arbitrary changes of
eigenbasis.

The default energy resolution per cluster is
$64\epsilon\max(1,d_{\max})\max_i |E_i|$ with machine epsilon for
the diagonalization precision and largest sector dimension $d_{\max}$. `energy_tolerance` overrides
it in absolute energy units. Zero requires exact numerical equality.
The solver rejects chains of overlapping near-degeneracies spanning
more than the resolution. Inspect the maximum resolution and merged
width in `ensemble["dephasing"]`. Large identity shifts and tiny
splittings warrant an explicit resolution check. A tolerance wider
than a physical splitting changes the ensemble.

## Ground-state cuts

```text
glc.renyi_entropy(calculation, *, planes, indices=(2,), threads=None, progress=None, plan_only=False)
```

```python
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
square = glc.model(cell, spin=.5, field=[2*3.044, 0, 0])
square.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])
ground = glc.nlce(square, ground_state=True, order=6, expansion=glc.rectangles())
x, y = ([1, 0], .5), ([0, 1], .5)
line = glc.renyi_entropy(ground, planes=[x], indices=[1, 2, 3])
corner = glc.renyi_entropy(ground, planes=[x, y], indices=[1, 2, 3])
print(line.entropy(index=1).at_order(6))
print(corner.entropy(index=2).at_order(6))
```

Start with an unmeasured `ground_state=True` calculation. Pass
`plan_only=True` to `glc.renyi_entropy` for a workspace estimate. The
ground-state solver follows `glc.nlce`, including its optional XDiag
route and its requirement that the lowest state be resolved and unique
on **every** cluster. A singlet dimer can have a unique ground state
even when its isolated spins are degenerate. In that case choose an
expansion such as `glc.cells()` with the two spins in one cell.

An iterative solve can fail in a single symmetry sector. If that happens,
GLC stops. Increasing `nlce_max_iterations` may help with slow convergence
but cannot waive the residual check. For real Hamiltonians, retry with
`limits={"thermal_real_arithmetic": False}` on `glc.nlce` to use complex
arithmetic. For small clusters, use `solver="ed"` if the dense plan fits
the memory budget. See [solver limits](nlce.md#optional-xdiag-solver).

One cut gives a line or surface entropy per primitive interface cell.
Two or three cuts isolate the signed mean edge or corner contribution
after subtracting lower-dimensional boundaries. Follow the
[cut conventions](renyi.md#calling-conventions) for normals, offsets
and indivisible blocks. The answer is in nats, with no per-spin divisor.
The ground ket is reshaped across each bipartition. Squared singular
values give the Schmidt probabilities $p_j$. GLC computes

$$
S_\alpha=\frac{\log\sum_j p_j^\alpha}{1-\alpha},\qquad
S_1=-\sum_j p_j\log p_j .
$$

All positive real indices are accepted. Very small indices amplify
roundoff in tiny Schmidt probabilities. Each bipartition supplies all
requested indices from one decomposition. GLC sums the entropies over
translated cuts with their signed multiplicities **before** linked
subtraction. The operation is nonlinear, so subtracting reduced density
matrices first would change the answer.

## Thermal logarithmic negativity

```text
glc.log_negativity(calculation, *, planes, threads=None, progress=None, plan_only=False)
```

For a spin-half Heisenberg chain with unit antiferromagnetic exchange,
a cut halfway between neighbouring sites gives one interface.

```python
import glc

heisenberg = glc.model()
a = heisenberg.add_spin(.5)
heisenberg.add_exchange(a, a, [1], 1)
thermal = glc.nlce(heisenberg, expansion=glc.sites(), order=6,
                   betas=[0, 1, 2, 3, 6], arithmetic="double")
cut = [([1], .5)]
plan = glc.log_negativity(thermal, planes=cut, plan_only=True)
print(plan.orders[-1]["largest_transpose_block"])
mixed = glc.log_negativity(thermal, planes=cut)
print(mixed.at_order(2))
print(mixed.at_order(6))
print(mixed.negativity.euler(start=4).at_order(6))
```

Supply an unmeasured thermal calculation with either `betas` or
`temperatures`. The input grid order is preserved. `mixed.negativity`
holds the increments and partial sums in nats per primitive interface
cell. `mixed.at_order(n)` is shorthand for `mixed.negativity.at_order(n)`.
The usual `energy`, `log_partition()`, `heat_capacity()` and thermodynamic
`entropy()` are available from the same spectra.

For each cluster and bipartition $A,B$, GLC forms the normalized thermal
state $\rho=e^{-\beta H}/Z$ across all sectors. Swapping the bra and ket
indices of $A$ gives a Hermitian matrix with real eigenvalues $\lambda_j$.
Its logarithmic negativity is

$$
E_N=\ln\|\rho^{T_A}\|_1
   =\ln\left(1+2\sum_{\lambda_j<0}|\lambda_j|\right).
$$

GLC sums these values over translated cuts **before** linked subtraction.
For a chain, write $P_n$ for the sum over the $n-1$ cuts of an open interval.
The bare result through order $n$ is $P_n-P_{n-1}$. At order two in this
example it is $\max(0,\ln[2/(1+3e^{-\beta})])$, zero through $\beta=\ln 3$.
Individual cut values are nonnegative. Linked increments, truncated sums
and the signed edge or corner contributions from multiple planes can be
negative. The [ground-state cut conventions](#ground-state-cuts) apply,
including the restriction that a cut cannot split a local block.

At large $\beta$, a unique cluster ground state gives the Rényi entropy
of index $1/2$. A degenerate ground space gives the thermal mixture over
the ground multiplet. In finite precision, check that $\beta$ times any
spurious splitting remains small. Near the onset of negativity, tiny
negative eigenvalues can also arise from roundoff. GLC retains them and
uses `log1p`. In `mixed["negativity_diagnostics"]`, `max_trace_error`
records the worst deviation from trace one. `max_small_negative_mass`
records the largest sum of negative magnitudes at or below
$16\epsilon d\max_j|\lambda_j|$ within their respective blocks of size $d$,
summed for one cut at one temperature. This is a sensitivity diagnostic.
Check small signals with both arithmetic settings.

### Cost and symmetry

The calculation needs dense ED. For each graph GLC stores eigenvectors
by connected component of the product basis and builds one temperature's
Gibbs matrices at a time. The partial transpose can mix the Hamiltonian
sectors. GLC permutes the possible nonzero entries of the **full**
component matrices to discover new blocks, then diagonalizes one block
at a time. For a conserved total $S^z$, the transposed matrix conserves
$S^z_A-S^z_B$. The same algorithm works with parity, unequal local
dimensions and complex interactions. If no decomposition is available,
the block can be the full Hilbert space.

The plan lists `max_density_entries` for one graph, `distinct_cuts`
summed across graphs at that order after symmetry and trivial-cut
reductions, and `largest_transpose_block`. Check `workspace_bound_bytes`
first. An oversized request can get a conservative bound before the
block dimensions are inspected. The
[dense solver options](nlce.md#dense-diagonalization-precision) apply
to both the Hamiltonian and the transposed matrices. Set
`limits={"sector_blocks": False, "nlce_automorphisms": False}` for a small
unreduced check. Forced sector streaming, probe batching and operator
basis reduction are unavailable for this nonlinear measurement.
Cuts use the full list of translated placements. As with ground-state
cuts, explicit axial and spin-space symmetry requests are unsupported.

## Scope and checks

All four calculations use the ordinary [schemes and limits](nlce.md).
Translations preserve the cell pattern. GLC keeps distinct placements
for state measurements and can reuse equivalent Hamiltonians for ED.
This avoids assuming that a spatial symmetry preserves a prepared
state or a particular cut. The plan records the effective reduction.
Use `result.save("state.json")` and `glc.Result.load("state.json")`
to retain the request and measured increments. Euler, Wynn and Padé
operations act on the cluster-order sequence separately at each time or temperature.

The [dense precision option](nlce.md#dense-diagonalization-precision)
applies to `glc.quench_nlce` and `glc.diagonal_ensemble_nlce` directly.
For entanglement, set `arithmetic="double"` on the ground-state
`glc.nlce` calculation. The Schmidt decomposition retains its ordinary
precision. The default dephasing tolerance and ground-state resolution
check account for the precision of the dense solve. The Krylov quench
solver requires the default arithmetic. At long times small energy
errors can accumulate into appreciable phase errors.

The implementation supports time-independent quantum Hamiltonians.
Ramps, mixed initial states, dissipative
evolution, Floquet protocols and equilibrium frequency-resolved response
are outside this interface. Krylov propagation only supplies real-time
expectations. The diagonal ensemble needs energy projectors and ground
entanglement needs a unique vector.

[Regression tests](../../tests/test_nlce_states.py) cover the exact
$\langle X\rangle=\cos^{2d}(2Jt)$ quench on a hypercubic Ising lattice,
coherence in a triplet, and the entropy $\log 2$ across a singlet.
Independent finite-system checks compare open-chain and mixed-spin
expectations, dephased Néel correlations and small square-lattice line
and corner terms. The [thermal cut tests](../../tests/test_nlce_negativity.py)
also compare the trace norm against singular values of independently
constructed finite Gibbs states, including mixed spins and complex exchange.
