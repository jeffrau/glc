# Strong coupling at fixed temperature

Use `glc.experimental.strong_coupling` when the strong part of a Hamiltonian
is a sum of independent finite blocks. The calculation keeps every level
of each block and expands in the remaining interactions at each requested
temperature. The unperturbed ground state may be degenerate. The interface
is experimental.

[Python guide](../python-interface.md) · [Block definitions](references.md#local-product-expansion) · [API index](api.md#experimental-calculations)

## Alternating Heisenberg chain

For a spin-half chain with alternating exchanges 1 and 0.2, take the bonds
of strength 1 as the blocks. Set $k_B=1$. The field couples to the sum of
both spins on each block.

```python
import glc

m = glc.model()
a, b = m.add_spin(.5), m.add_spin(.5, [.5])
m.add_exchange(a, b, [0], 1.)
m.add_exchange(b, a, [1], .2)
calc = glc.experimental.strong_coupling(
    m, blocks=[[a, b]], order=4, temperatures=[.1, .2, .4, .8, 1.6])
calc.add_observable("z", glc.spin("z"))
r = calc.run(threads=1)
c = r.heat_capacity(per="site")
chi = r.susceptibility("z", per="site")
print(chi.series(index=2).coefficients)
print(c.evaluate(1., order=4))
```

The physical Hamiltonian is $H_0+\lambda V$ at $\lambda=1$. Each coefficient
of order $n$ already includes the factor $0.2^n$. Use `c.evaluate(.5)` to
halve the weak exchange. Compare consecutive orders before interpreting a
truncated sum. A small last term alone gives no error bound.

## Square bilayer

The two spins on a rung are half a lattice spacing apart. The first
distance shell contains the rungs and the second contains the nearest
neighbours within both planes. Keep each rung together in one block.

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a, b = cell.add_site([0, 0, -.25]), cell.add_site([0, 0, .25])
m = glc.model(cell, spin=.5)
m.add_exchange(glc.neighbours(cell), 1.)
m.add_exchange(glc.neighbours(cell, shell=2), .2)
calc = glc.experimental.strong_coupling(
    m, blocks=[[a, b]], order=4, betas=[0., .5, 1., 2.])
calc.add_observable("z", glc.spin("z"))
result = calc.run(threads=1)
print(result.energy().evaluate(1.))
print(result.susceptibility("z").evaluate(1.))
```

## Individual spins in a field

For a high-field reference at fixed temperature, leave each spin in
its own block. The local field belongs to $H_0$ and the exchange to
$V$. The expansion includes the thermally populated levels of every spin.

```python
import glc

m = glc.model(field=[0., 0., 1.3])
a = m.add_spin(1.5)
m.add_exchange(a, a, [1], [[.31, .05, .06], [-.03, -.25, .05], [.04, -.07, .14]])
calc = glc.experimental.strong_coupling(m, order=4, betas=[.2, 1., 3.])
calc.add_observable("q", glc.spin([.31, .19, .71]))
r = calc.run(threads=1)
print(r["algorithm"])  # zeeman
print(r.susceptibility("q").series(index=1).coefficients)
```

The default `algorithm="auto"` selects `"zeeman"` when each block is
one physical spin with only a local Zeeman Hamiltonian, the perturbation
consists of bilinear spin exchanges, and the optional probe is a spin
or magnetic moment. Spins, local field axes, splittings and $g$ tensors
may differ between sites. Zero fields, anisotropic exchanges and weighted
probes are allowed. GLC checks the construction of the Hamiltonian.
Nearly equal numerical level spacings alone cannot establish this structure.

For other inputs, including composite blocks, raw local matrices,
nonzero onsite anisotropies and general matrix probes, automatic
selection uses `"paths"`. Request `algorithm="zeeman"` to require a
supported spin calculation or `algorithm="paths"` for a general
comparison. The result records the algorithm used in `r["algorithm"]`.
A resource limit still applies after selection.

In each local field frame a spin operator changes the level number by
$0$ or $\pm1$. Write the visited numbers as $k+r(t)$ with $\min r=0$.
For splitting $h$, changing $k$ adds the same energy $hk$ to every
interval. Its Boltzmann factor $e^{-\beta h k}$ can be summed with
the ladder matrix elements over $0\leq k\leq 2S-\max r$ independently
on each site. Only the relative paths enter the common time integral.
Equal splittings allow an additional integer count of the interval
energies. This removes the product of starting-level counts. The number
of ordered exchanges and relative paths still grows rapidly with order.
A nonconserved susceptibility adds up to two more insertions.

## Inputs and results

With `import glc.experimental as ex` the constructor has the signature

```text
ex.strong_coupling(m, *, order, temperatures=None, betas=None, blocks=None, strong=None, block_origins=None, reference_exchanges=None, algorithm='auto', limits=None)
```

- The [block partition](references.md) uses the same `blocks`, `strong`,
  `block_origins` and `reference_exchanges` as `glc.local_product`.
  Explicit finite matrix sites also work. Their `h0` belongs to $H_0$,
  their `v` to $V$, and interblock products to $V$. The perturbation
  may contain onsite terms and interactions on pairs of blocks.
- Supply exactly one of `temperatures` ($T>0$) and `betas` ($\beta\ge0$).
  A scalar or a nonempty sequence works. Columns follow the supplied order,
  including repeated entries. The solver evaluates distinct inverse
  temperatures once. The coefficients are ordinary powers of $\lambda$.
- Request up to one Hermitian translation sum $Q$ of block-local operators
  with `add_observable(name, op)`. Spin, moment and matrix probes work.
  An operator connecting different blocks, a spatial response or a dynamical
  measurement is outside this interface.
- For $p=\log Z$ per cell, `log_partition()` returns $p$, `free_energy()`
  returns $-p/\beta$, `energy()` returns $-p'$, `entropy()` returns
  $p-\beta p'$ and `heat_capacity()` returns $\beta^2 p''$.
  The field enters as $-sQ$. The methods `expectation(name)` and
  `susceptibility(name)` give $\partial_s p/\beta$ and
  $\partial_s^2p/\beta$ at zero source. The latter is the connected static
  Kubo response, including for noncommuting $Q$.
- At $\beta=0$ the free energy and temperature entries are `None`.
  The other quantities use their analytic limits. Asking for a free
  energy series at this point raises an error.
- The default is `per="cell"`. Use `per="site"` when the physical spin count
  is known. Each grid exposes `coefficients[n][index]`, `series(index=i)`
  and `evaluate(x, order=k)`. Save with `r.save("result.json")` and
  reload with `glc.Result.load("result.json")`.
- Requests use floating arithmetic and orders 0 through 10. Order is a
  syntactic limit. The cost depends strongly on the local transition
  matrices, independent gaps, graph geometry and source. Even low orders
  may be expensive for dense interactions.

## Imaginary time

Both `"paths"` and `"zeeman"` work with closed sequences of local
transitions. Each sequence with $m$ events and one marked time origin
has $m$ intervals of constant energy. The convolution of their exponential
weights has Laplace transform

$$
\widehat D_m(p)=\prod_{i=1}^m(p+E_i)^{-1}.
$$

Each added interval multiplies this expression by one linear denominator.
Partial fractions give a finite sum of $c\,\beta^k e^{-\beta E}/k!$.
A repeated pole raises $k$ by one. Near coincidence or severe cancellation
the evaluator uses the equivalent divided differences of the exponential,
with a local series for small arguments. Distinct energies stay distinct.
There is no imaginary-time grid or quadrature. The integration over the
marked time supplies a factor $\beta$. Dividing by the number of copies of
the marked event compensates for the choice of origin.

The solver combines physical couplings on each pair before constructing
transitions. For each monomial it divides the trace by the product of
the **source-dependent** single-block partition functions. Let $R$ denote
the resulting series and $W=\log R$. Multiplication takes the union of
the interaction supports, including overlaps. The recurrence
$\lambda R'=(\lambda W')R$ with derivatives in $\lambda$ gives the linked
weights. Disconnected trace coefficients factorize. Equivalent graphs
retain all lattice placements and child multiplicities.

Use `algorithm="dense"` for small checks. It computes the matrix exponential
with truncated polynomial scaling and squaring and subtracts connected
children from the logarithm on each cluster. All three algorithms use the
same model compiler and embedding machinery.

## Performance and controls

`limits` accepts `local_graphs`, `selection_rules`, `thermal_scalar_sources`
and `thermal_bridge_responses`. Set a flag to `False` to disable graph
reuse, selection rules, conserved-charge weighting or bridge factorization,
respectively. For the direct trace comparison disable all three optional
contractions with the same algorithm.

```python
limits = dict(thermal_bridge_responses=False, thermal_two_cuts=False,
              thermal_dense_supports=False)
```

The two contraction controls apply to both `paths` and `zeeman`, including automatic
selection of either solver. Each accepts `"auto"` (default, also `True`),
`"off"` (also `False`) or `"force"`. The automatic choice uses the actual
interaction transitions, perturbation degree, source, number of temperatures
and worker workspace. These costs are estimates. Repeating the calculation
with the optimization disabled can be faster, especially for sparse
interactions, high channel counts or irregular spectra.

For a diagnostic use `limits={"thermal_two_cuts": "force"}` or
`limits={"thermal_dense_supports": "force"}` on a small calculation.
Forcing two cuts disables dense replacement and applies after single
bridges. Forcing dense supports includes **every** support with fewer
links than the order, even where the cost estimate would reject it.
The other terms still use the normal solver. A forced contraction must
occur at least once and satisfy the workspace guard. Forcing both
together or forcing either with the separate `algorithm="dense"` reference
is an error.
Set `selection_rules` to `False` as well to disable independent symmetry
pruning.

### Singly used bridges

Both `"paths"` and `"zeeman"` automatically split a term when an interaction
occurs exactly once in that term and removing it disconnects the support.
For example, in the product $V_{12}^2 V_{23}$ the second link separates
block 3 from blocks 1 and 2. The first link still has to be treated twice.
A triangle with each link used once has no bridge.

Write the separating link as $y\sum_i c_i A_i\otimes B_i$ and let $H_L$
and $H_R$ include the other interactions and the applied source. Cyclicity
of the trace gives

$$
\left.\partial_y Z\right|_{y=0}
= -\beta\sum_i c_i
\mathrm{Tr}_L(A_i e^{-\beta H_L})
\mathrm{Tr}_R(B_i e^{-\beta H_R}).
$$

The two traces can be expanded independently. The algorithm sums over
the endpoint operators before the ordinary normalization, logarithm and
linked subtraction. This holds for nonzero thermal averages and for
operators that do not commute with their local Hamiltonians. In the second
source derivative the two insertions can be on either side together, or
one on each side with a factor of two. If symmetry forces both detached
averages to vanish, only the cross term survives.

For thermodynamics without a source, both solvers also try to prove
that every such bridge gives zero. After the ordinary unitary symmetry
test, they look for a time-reversal symmetry in the physical basis of
each block. The test allows complex conjugation with independent signs
on basis states and optional reversal of the basis order. All reference
Hamiltonians, including fields, must be invariant. Each nonzero link
must be a real sum of products of odd Hermitian operators. The test
requires exact matrix identities and only two-block perturbations.

Each detached trace above is then real by Hermiticity and equal to
minus its complex conjugate by symmetry. The cancellation applies
to the complete trace. It does not eliminate repeated links or cycles.
An observable can leave a source derivative on each side, so this test
is disabled for measured requests. If no symmetry is proved the solver
keeps the terms. The dense reference never uses this shortcut.

`r["odd_bridges"]` reports either proof and `r["antiunitary_bridges"]`
specifically reports the time-reversal proof. To disable just this
second test use `limits={"thermal_time_reversal": False}`.

A shared planner caches partial traces within a support. It can split a
fragment again, stopping at two marked endpoints, or one with a conserved
charge, to limit the intermediate work. It evaluates the marked trace
weights analytically at $\beta=0$. A charge is used as a weight only after
checking the matrices and transitions. Otherwise the algorithm inserts
the probe explicitly. The dense reference remains independent of the
bridge calculation.

### Two interaction insertions across a cut

Imagine a chain with each of three links used twice. Cutting the middle
link leaves two insertions on each component. The same construction
applies to a cycle cut at two distinct links used once each. Keep their
common separation $\tau$ until both traces have been computed.

Let $H_L,H_R$ contain the interactions and any source on their own side.
Write each crossing as $V_i=\sum_a c_{ia} A_{ia}\otimes B_{ia}$.
For $C_L(ia,jb;\tau)=\mathrm{Tr}[e^{-(\beta-\tau)H_L}A_{ia}
e^{-\tau H_L}A_{jb}]$ and the corresponding $C_R$ with $B$,
the coefficient of the two crossings in the partition function is

$$
\frac{\beta}{1+\delta_{ij}}\sum_{a,b}c_{ia}c_{jb}
\int_0^\beta C_L(ia,jb;\tau) C_R(ia,jb;\tau)\,d\tau .
$$

The factor of two in the denominator applies only to two copies of
the same link. The two components can have different dimensions. Their
complex amplitudes are multiplied before taking the real part. This
matters for noncommuting probes and directed exchange.

Each side supplies interval energy lists on the two arcs of the time
circle. To multiply two convolutions on the same arc, interleave their
events. Every step on a rectangular grid advances one list and adds
the current sum of the two energies. Equal lists at the same grid
point combine with their multiplicities. The remaining integral is a
convolution, so it concatenates the two resulting arcs. This reuses
the analytic interval evaluator above without an imaginary-time grid.
The number of distinct interleavings can still grow combinatorially.

The general path solver groups identical pairs of arcs and then identical
lists of interval energies before evaluating the temperature grid. Only
exactly equal keys combine. A conserved source contributes its powers of
$\beta$ at evaluation. The Zeeman solver keeps separate amplitudes at
each temperature because its local traces already include Boltzmann
weights.

For short sums of Hermitian products, the path solver can work directly
with the factors. After a basis change or filtering, it tries to recover
a short sum from the rotated factors. It removes local entries unused by
every surviving bond transition and completes each factor by Hermitian
conjugation. Completing the factors separately can change the rounded
entries of their product. Also, a joint transition may have been
removed even though both local transitions still occur.

If that first attempt fails on an unfiltered link, the solver tries
to complete the Hermitian triangle of the **product**. For a small
number of missing joint entries it can also replace entire rows or
columns in the table of left and right transitions using the accepted
bond values. A single bridge needs Hermitian endpoint operators. Two
crossings can instead carry a complex operator and its adjoint in
separate channels. When the support workspace allows, translated copies
reuse the checked factors within the request.

Every proposed reconstruction must match **all** accepted matrix
elements, including zeros, exactly at the working precision. There is
no approximate rank truncation. If verification fails, the channel
count or memory cost is too high, or large cancelling terms make a
split unsafe, the solver can use matrix units of the assembled link
or evaluate the trace directly. For comparison set
`limits={"thermal_compact_corrections": False}` to keep only the first
reconstruction attempt.

### Dense evaluation on individual supports

For a small support with many repeated insertions, polynomial scaling
and squaring can be cheaper than following every transition. For product
dimension $D$ and order $n$, each polynomial squaring costs up to
$O(n^2 D^3)$ per temperature and the matrices occupy $O(n D^2)$ space.
The solver uses the same normalized trace as in the path calculation.
It removes all proper subsets of the support, including disconnected
products, before the usual linked logarithm. The independent dense
algorithm instead takes a logarithm on each finite cluster first.

The result keeps its primary solver in `r["algorithm"]`. Inspect
`r["supports"]` for the actual work. `dense_supports` counts replacements,
`double_cuts` and `loop_cuts` count accepted two-insertion splits including
recursive fragments, `cut_hits` counts cached fragment reuse and
`arc_pairs` counts joined records. `cut_skips` counts candidate splits
left on the original route by the automatic cost checks. Its breakdown
is `cut_work_skips`, `cut_channel_skips` and `cut_memory_skips`.
`max_input_factors` records the longest input sum examined by the path
solver and `max_cut_channels` the largest endpoint count considered for
two crossings. `compact_links` counts uses of short decompositions,
including `certified_links` that passed the reconstruction check.
`factor_mismatches` counts failed first reconstructions. Of these,
`corrected_links` counts successes on the second attempt and
`max_corrected_channels` gives their largest channel count.
`matrix_unit_links` also includes cases where the solver never tried
a compact decomposition.

When a selection rule proves that a support contributes zero through
the requested order, its placements and subgraph references remain in
the catalogue. All such supports share one zero grid during subtraction.
`coefficient_bytes` counts the payload of the raw and linked coefficient
arrays for the surviving graphs at each size. Catalogue metadata,
the shared grid and worker scratch space cost additional memory. In
particular, two-crossing caches can cost more than a direct trace.

### Numerical controls

The path and Zeeman solvers take one triangle of each validated Hermitian interaction
and construct the reverse transition by conjugation. In a rotated block
basis, `selection_rules` also removes transitions at the scale of roundoff.
The cutoff uses 64 machine epsilons of the working precision times the smallest
nonzero product of coefficient magnitude and factor norms on that support.
Charge comparisons use the local probe norm. If nonzero real or imaginary
parts within an input matrix span more than half the working precision,
the path solver skips this cleanup. The same guard applies separately to
the weighted components of each block's probe. The solver keeps the original
energy gaps, even when a gap is tiny compared with the spectral width.
For measurements sensitive to very weak transitions, compare against
`limits={"selection_rules": False, "thermal_scalar_sources": False}` or
use `algorithm="dense"` on a small system.

`calc.run(progress=callback)` calls `callback(size, count)` on the calling
thread once the finite traces of a support size have completed. The count
is the number of placements before graph reuse. With a callback, workers
finish one size before starting the next. Without one, the scheduler can
mix sizes. A single expensive support can still take time between reports.

Set `max_clusters`, `max_states`, `max_local_dimension`,
`max_support_workspace_bytes` and `max_local_workspace_bytes` to limit
the calculation. The state cap applies to the full product dimension.
Workspace estimates cover solver buffers and tables, and are distinct
from process RSS. If the general bridge calculation exceeds its worker share,
the solver releases the fragment tables and retries the support directly
within that share. A path calculation exceeding its worker share can retry
alone within the aggregate cap. Excessive tables cause a refusal.
The solver never lowers the requested order to meet a budget.

`r["supports"][k]` reports placements, distinct graph jobs, pruned jobs,
bridge splits, closed paths, energy tables and estimated workspace by
number of distinct weak supports $k$. `bridge_monomials` counts the original
terms evaluated by the general factorization. `bridge_splits` includes
recursive splits and the specialized odd-bridge response rule.
`fragment_cache_hits` counts reuse and `bridge_retries` counts supports
retried directly after a bridge workspace refusal. For `"zeeman"`, `spin_traces`
counts cached one-site traces and `ladder_paths` counts completed
relative paths before grouping their amplitudes. `r["elapsed_seconds"]` separates
preparation, finite traces and linked subtraction. No ground-state
precision guarantee follows at very large $\beta$. Tiny thermodynamic
signals can be lost to cancellation. At order $n$ the logarithm can
subtract contributions that grow as $\beta^n$. Check several temperatures
when using a cold run to estimate a ground-state coefficient.
