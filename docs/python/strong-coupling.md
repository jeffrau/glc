# Strong coupling at fixed temperature

Use `glc.experimental.strong_coupling` when the strong part of a Hamiltonian
is a sum of independent finite blocks. The calculation keeps every level
of each block and expands in the remaining interactions at each requested
temperature. The unperturbed ground state may be degenerate. The interface
is experimental.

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

For a square bilayer use the same construction with one dimer on every
square lattice site. Both planes contribute to each coupling between dimers.

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a, b = cell.add_site([0, 0, -.25]), cell.add_site([0, 0, .25])
m = glc.model(cell, spin=.5)
m.add_exchange(a, b, [0, 0], 1.)
for d in ([1, 0], [0, 1]):
    m.add_exchange(a, a, d, .2)
    m.add_exchange(b, b, d, .2)
calc = glc.experimental.strong_coupling(
    m, blocks=[[a, b]], order=4, betas=[0., .5, 1., 2.])
calc.add_observable("z", glc.spin("z"))
result = calc.run(threads=1)
print(result.energy().evaluate(1.))
print(result.susceptibility("z").evaluate(1.))
```

## Inputs and results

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

The default `algorithm="paths"` works with closed sequences of local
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
children from the logarithm on each cluster. Both algorithms use the
same model compiler and embedding machinery.

## Performance and controls

`limits` accepts `local_graphs`, `selection_rules`, `thermal_scalar_sources`
and `thermal_bridge_responses`. Set a flag to `False` to disable graph
reuse, selection rules, conserved-charge weighting or cutting
a singly used bridge into two response calculations, respectively.
A bridge is an interaction whose removal disconnects the graph. If an
exact symmetry makes the detached one-point functions vanish, a single
use of that bridge needs a source on each side. A conserved charge can
be inserted as a weight only after checking the matrices and transitions.
Otherwise the algorithm explicitly inserts the field operators.

The path solver takes one triangle of each validated Hermitian interaction
and constructs the reverse transition by conjugation. In a rotated block
basis, `selection_rules` also removes transitions at the scale of roundoff.
It uses 64 machine epsilons of the working precision times the smallest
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
from process RSS. A path calculation exceeding its worker share can retry
alone within the aggregate cap. Excessive tables cause a refusal.
The solver never lowers the requested order to meet a budget.

`r["supports"][k]` reports placements, distinct graph jobs, pruned jobs,
bridge splits, closed paths, energy tables and estimated workspace by
number of distinct weak supports $k$. `r["elapsed_seconds"]` separates
preparation, finite traces and linked subtraction. No ground-state
precision guarantee follows at very large $\beta$. Tiny thermodynamic
signals can be lost to cancellation.
