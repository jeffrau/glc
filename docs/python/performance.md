# Symmetry, memory and planning a run

[Python guide](../python-interface.md) · [Accuracy](accuracy.md) · [Extrapolation](extrapolation.md)

For a large calculation, start with two or three adjacent orders of
the **same request**. Check the coefficients against a simpler control,
identify which part of the calculation grows fastest, then estimate
one more order. Here we can check that prediction against a measured
ninth-order run.

## Establish a control calculation

Consider a spin-half square lattice with unit lattice spacing,
$H_0=-3\sum_i S_i^z$ and $V=-\sum_{\langle ij\rangle} S_i^x S_j^x$.
We want the one-particle dispersion. There are no intensity requests.
The first-order hopping to a neighbor is $-1/4$. Summing the four
hops at $q=0$ gives a first-order gap coefficient of $-1$.

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
a = cell.add_site([0, 0])
magnet = glc.model(cell, spin=0.5, field=[0, 0, 3])
xx = [[-1, 0, 0], [0, 0, 0], [0, 0, 0]]
magnet.add_exchange(glc.neighbours(cell), xx)

def calculation(n, symmetry=False, limits=None):
    calc = glc.high_field(magnet, order=n, symmetry=symmetry, limits=limits)
    calc.add_excitations()
    return calc

plain = calculation(5)
print(plain.describe())
events = []
control = plain.run(threads=1, progress=lambda n, count: events.append((n, count)))
print(events)
print(control["cluster_count"], control["largest_cluster_states"])
print(control.band_series([0, 0]).coefficients[:3])
```

At order five this example gives 268 clusters, a largest state count
of 64 and a zone-center series beginning $(3,-1,-1/12)$. The
progress callback receives pairs of integers. Here the first is the
number of interaction terms in a support and the second counts
enumerated translation classes at that size. In other algorithms the
unit changes. For instance, the rectangle method reports Hilbert
space sizes. These counts are poor estimates of the fraction of
wall time remaining.

```text
calc.describe()
calc.request()
calc.site_map()
calc.run(*, threads=None, progress=None)
glc.run(configuration, *, order=None, threads=None, symmetry=None, progress=None, arithmetic=None, wave_storage=None)
glc.symmetry(configuration, *, internal=False)
```

`describe()` and `request()` inspect the plan without solving it.
Use `calc.site_map()` to check which physical spins, translated images
and exchanges belong to each compiled block before committing to a run.
The builder keeps the physical site map on grouped results. Use
`glc.run(calc.request(), symmetry=False)` for a control with a
Boolean override. For inverse mapping to the original spin handles
prefer the [builder route](references.md#inspect-the-calculation-and-control-its-cost).
Record the settings under `r["input"]` and the actual `r["algorithm"]`,
`r["backend"]` and `r["worker_threads"]` alongside timings.

## Check the symmetry action

For a local-product request, `glc.symmetry(cfg, internal=True)` checks
[internal actions](sectors.md#when-a-symmetry-protects-a-pair) on the reference and the
perturbation. This works without spglib. The default call below
inspects the spatial reduction. For singlet blocks or supplied joint
generators, check `compact_representation_solves` after running. Compare
to the same policy with `limits=dict(compact_states=False)` to measure
the benefit. The solver may have to retain a complete multiplet even
when a probe excites just one magnetic component.

The space group of the geometry supplies candidates. A valid
operation must also preserve the reference splitting, local spaces
and couplings. The response calculation has to transform the
operators consistently. A grouping into dimers can remove a symmetry
of the original lattice if it breaks up a reference block.

```python
if glc.has_spglib:
    reports = {}
    for action in ("fixed", "axial", "spin_space"):
        settings = dict(enabled=True, action=action)
        plan = calculation(5, settings)
        group = glc.symmetry(plan.request())
        reports[action] = group
        print(action, group["verified_operations"], group["rejected"])

    reduced = calculation(5, True).run(threads=1)
    print(reduced["symmetry"]["clusters_reused"])
    print(reduced["kernel_cache"])
```

`glc.symmetry` checks a compiled configuration without doing a series
calculation. Use `symmetry=True` for the default fixed spin axes.
With a mapping set **`enabled=True`** to request reduction during
the run, then select an `action`.

| Action | Meaning |
|---|---|
| `"fixed"` | Permute sites while keeping spin coordinates fixed. |
| `"axial"` | For a spatial orthogonal matrix $Q$, transform spins by $\det(Q)Q$. |
| `"signed_permutations"` | Try proper signed permutations of the spin axes for each lattice map. |
| `"spin_space"` | Infer a common orthogonal spin transformation compatible with the terms and reference. |
| `"explicit"` | Supply generators, including representations in site-dependent local bases. Works without spglib. |

The first four searches require spglib. For supported actions,
`antiunitary=True` also permits antiunitary operations. It is
incompatible with `"fixed"`. For the square lattice above the fixed,
axial and spin-space searches give 8, 2 and 8 verified operations
respectively. A spatial quarter turn preserves the bonds if we keep
the spin axes fixed. Rotating the spins with the lattice would
replace $S^x S^x$ by $S^y S^y$. This explains why the choice of
action matters.

Inspect `group["operations"]`, including `rotation`, `basis_map`
and `basis_shift`. A map can permute sites and move them to different
cells. The `rejected` dictionary counts failure reasons, such as
`exchange_tensor` or `onsite_or_field`. A lower-dimensional system
can reject a rotation that mixes a periodic direction with a
nonperiodic one. Several internal actions can induce the same lattice
map, so the counts need not sum to the number of distinct maps.

For calculations with separate passes, inspect `passes` when present.
A symmetry can mix probe components. GLC can compute additional
components internally and transform the requested tensor. For a
timing comparison, use the same probes with and without symmetry.
For general local matrices, supply explicit generators.

### High-field bond clusters

With `symmetry=True`, the floating and quad spin solvers can grow one
representative of each spatial orbit of interaction clusters. In this
mode `max_clusters` and the progress callback count representatives.
Check `result["cluster_limit_counts"]` for the unit in use.

| Result | What it counts |
|---|---|
| `cluster_count` | All placements up to translations, before final selection |
| `cluster_orbits` | Stored representatives, or zero when orbit growth is inactive |
| `clusters_pruned` | Translated placements removed by the final selection rule |
| `cluster_orbits_pruned` | Representatives removed by that rule when high-field orbit growth is active |

The calculation restores the physical displacements and spin actions
before assembling the one-particle spectrum. To measure the cost of
storing all translated placements while still reusing symmetry-related
solves, set `limits={"high_field_orbits": False}`. For a control without
spatial reduction use `symmetry=False`. Topological graph reuse is
independent of both settings.

### Compare all hopping coefficients

In a common flavor basis and gauge, compare every displacement and
power. A symmetry error can vanish at one high-symmetry momentum.
Treat an absent entry of a computed sparse hopping table as zero.

```python
def hopping_difference(left, right):
    if left.order != right.order or not left.hopping or not right.hopping:
        raise ValueError("need two hopping tables at the same order")
    h, k = left.hopping, right.hopping
    zeros = (0j,) * (left.order + 1)
    return max(abs(x-y) for key in h.keys() | k.keys()
               for x, y in zip(h.get(key, zeros), k.get(key, zeros), strict=True))

if glc.has_spglib:
    difference = hopping_difference(control, reduced)
    print(difference)
```

Here the two calculations agree through fifth order. With fixed axes
GLC reuses 221 of the 268 clusters by symmetry. `kernel_cache` also
reports hits from equivalent finite Hamiltonians. These reductions
overlap. Adding their counts would double count some savings.
For independently rotated local bases compare band energies, physical
tensors and the [summed weight of a degenerate group](excitations.md#degenerate-lines-and-neutron-weights)
before comparing individual matrix elements.

### Inspect an onsite anisotropy

For a spin-one term $D(S^z)^2$, set $D=1$. The rank-zero part shifts
all levels and the rank-two part selects an axis. GLC's irreducible
spin tensors let you inspect this distinction in the original spin
basis ordered by decreasing $m_z$.

```python
onsite = [[1, 0, 0], [0, 0, 0], [0, 0, 1]]
components = glc.spin_multipoles(onsite)
t20 = glc.spin_tensor(spin=1, rank=2, q=0)
print(components[2])              # q = -2, -1, 0, 1, 2
print([t20[i][i] for i in range(3)])
```

The normalized tensor $T_{20}$ is
$\operatorname{diag}(1,-2,1)/\sqrt6$.
`components[k][q+k]` is $\mathrm{Tr}(T_{kq}^\dagger H)$.
The quadrupole coefficient is $\sqrt{2/3}$. The presence of an
anisotropy can restrict the spin transformations even if the dipole
component vanishes. The [spin-space search](nlce.md#inferred-spin-space-rotations)
uses the full onsite operator for verification.

## Estimate one more order

Measure wall time around the calculation itself. Leave plotting,
file output and subsequent diagonalizations outside the timer.

```python
from time import perf_counter

def measure(n, *, threads=1, symmetry=glc.has_spglib):
    calc = calculation(n, symmetry=symmetry)
    start = perf_counter()
    result = calc.run(threads=threads)
    elapsed = perf_counter() - start
    return result, elapsed

trials = {}
for order in (5, 6, 7):
    result, seconds = measure(order)
    trials[order] = seconds
    print(order, seconds, result["cluster_count"], result["largest_cluster_states"])

estimate = trials[7] * (trials[7] / trials[6])
print("Local order-eight estimate in seconds", estimate)
print(result["phase_seconds"])
print(result["enumeration"]["worker_threads"])
```

For an initial estimate use $t_{n+1}\simeq t_n(t_n/t_{n-1})$.
Compare the last two growth factors. For alternating even and odd
costs, compare orders of the same parity instead. A change of
algorithm, a new observable or a loss of symmetry calls for a new
measurement.

### Measured square-lattice example

These are local measurements of `measure` on a Ryzen 9 9950X under
Linux with the same field, exchange and excitation request
as above. Each row uses three fresh Python processes. Times are
medians around `calc.run`. Peak memory is the largest process
high-water mark across those runs, including Python. The clock
starts after imports and model construction.

| Order | Workers | Fixed-axis reduction | Clusters | Reused by symmetry | Largest state count | Wall time (s) | Peak RSS (MiB) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 6 | 1 | On | 892 | 746 | 128 | 0.0169 | 30.5 |
| 7 | 1 | On | 3,080 | 2,512 | 256 | 0.0682 | 42.2 |
| 8 | 1 | On | 10,721 | 8,357 | 512 | 0.322 | 96.3 |
| 9 | 1 | On | 38,134 | 28,017 | 1,024 | 1.613 | 334.4 |
| 8 | 1 | Off | 10,721 | 0 | 512 | 0.838 | 95.8 |
| 8 | 4 | On | 10,721 | 8,357 | 512 | 0.294 | 97.6 |
| 9 | 4 | On | 38,134 | 28,017 | 1,024 | 1.447 | 337.2 |

The order-seven and order-eight serial timings predict
$0.322^2/0.0682\simeq1.52$ seconds for order nine. We measured 1.61.
At order eight symmetry reduced wall time by about a factor of 2.6,
while peak memory changed very little. Four workers produced a more
modest gain. The largest state count doubled from order eight to
nine, while peak RSS grew by a factor of about 3.5. Stored cluster
weights and enumeration can grow independently of a single solve.

To repeat a row on Linux, start a fresh interpreter with the model
and `measure` definitions. For example, use `measure(8, threads=4,
symmetry=True)` and read `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024`
in MiB immediately afterwards. Import `resource` first. The units of
`ru_maxrss` depend on the operating system. The numbers above are a
worked estimate for this request, not defaults or scaling guarantees.

### Read the timings

- `threads=1` gives the serial control. A larger team requires
  `glc.has_openmp`. Inspect `worker_threads` on the result and
  under `enumeration` separately. Eligible supports at the same
  size may run concurrently. A chain with a single representative
  at a given size offers little work to distribute.
- `phase_seconds["total"]` is solver wall time. Some phases sum worker
  durations. Inspect `phase_timing` when present. Never infer wall
  time by summing overlapping phases. For thermal runs, set
  `limits={"thermal_profile": True}` to inspect additional
  worker timings.
- A separate equal-time pass or pair solve can have its own team
  and counters. Include [measurements evaluated on demand](correlations.md#cost-of-reading-a-result)
  in the timing if you need them.

### Onsite perturbations in a site expansion

For a transverse field perturbing a diagonal Ising Hamiltonian, an
eighth-order hopping calculation needs at most five active sites.
The site bound also works
with unequal spins, arbitrary local axes and diagonal counterterms.

In a numerical ground-state result, `result["site_onsite_bound"]`
reports whether the solver used this rule for the coefficients. When
true, `result["site_support_limit"]` gives the enumeration ceiling.
It can remain at the original size if the solver needs larger clusters
to check the reference. For a control, set
`limits={"site_charge_pruning": False}` on the calculation. This
also disables the pair-flip bounds. To keep the coefficient rule
and repeat the full reference checks, use
`limits={"reference_certificate": False}`.

## Local state spaces and wave storage

A block calculation has additional opportunities to reduce the
finite Hilbert space. Local symmetry labels can guide basis selection
even with lattice symmetry disabled. The compact solver discovers
configurations needed by the expansion when it can certify the
reference. A sparse wave stores nonzero wave coefficients on that
support. These are separate decisions.

```python
chain = glc.model()
left = chain.add_spin(0.5, [0])
right = chain.add_spin(0.5, [0.5])
chain.add_exchange(left, right, [0], 1)
chain.add_exchange(right, left, [1], 0.2)

def run_dimer(storage):
    calc = glc.local_product(chain, blocks=[[left, right]], order=4,
                             symmetry=False, wave_storage=storage)
    calc.add_excitations()
    return calc.run(threads=1)

modes = {s: run_dimer(s) for s in ("auto", "dense", "sparse")}
for mode, run in modes.items():
    print(mode, run["dense_wave_solves"], run["sparse_wave_solves"])
    triplet, = run.branches([0.5])
    print(triplet.energy.coefficients)
```

The fourth-order triplet energy at $q=1/2$ starts at
$1+0.1\lambda+0.005\lambda^2$. All three storage choices should
agree. In the measured build, `"auto"` used three dense solves and
one sparse solve. The policy selects storage per finite problem.
Use `"dense"` or `"sparse"` for a controlled comparison. A sparse
representation has its own indexing and intermediate storage costs.
The input `wave_storage` does not change the requested particle sector.

## Diagnose a stopped calculation

This example deliberately lowers three different limits. Always
read the name of the limit before changing anything.

```python
def diagnose(limits):
    try:
        calculation(5, limits=limits).run(threads=1)
    except (ValueError, RuntimeError) as error:
        return str(error)
    return "completed"

print(diagnose({"max_states": 32}))
print(diagnose({"max_clusters": 100}))
print(diagnose({"max_support_workspace_bytes": 16}))
print(diagnose({}))
```

| Limit | Meaning and first check |
|---|---|
| `max_states` | Optional cap on each support. Here 32 excludes a needed 64-state basis. Omit the key for no count cap. Zero is invalid. |
| `max_clusters` | Optional positive integer cap on the inventory counted by the algorithm. Omit it or use Python `None` (JSON `null`) for no count cap. When present, `r["cluster_limit_counts"]` names the counting unit. |
| `max_support_workspace_bytes` | Default 8 GiB. Shared inventories use the aggregate budget. Concurrent local index and sparse workspaces use per-worker shares where applicable. |
| `max_local_workspace_bytes` | Default 8 GiB. Dense thermal measurements divide this total once across the requested workers. At 32 workers each gets 256 MiB for spatial susceptibility, frequency moments or Fisher information. Local-product wave histories share a batch allowance. |
| `max_local_dimension` | Dimension of one input block. The local default is 4096. Check the grouping before raising it. |
| `max_pair_workspace_bytes` | Pair batch target. The automatic target is 8 GiB and can schedule a larger job alone. An explicit limit also constrains a single job. |
| `exact_workspace_bytes` and `exact_retained_bytes` | Separate rational budgets for concurrent work and required retained data. Defaults are 2 GiB and 8 GiB respectively. |

Use `limits={"max_clusters": 100_000}` to stop if the inventory would
exceed 100,000 entries. For a memory budget alone, use
`limits={"max_support_workspace_bytes": 2 << 30}` for 2 GiB. A large
explicit count never overrides a byte limit. The inventory and solve counts
can differ. Several clusters can share a solve. For numerical
cluster sums, inspect [the NLCE plan](nlce.md#inspect-the-calculation)
to compare the two counts.

On routes using the shared enumerator,
`r["enumeration"]["inventory_peak_bytes"]` estimates the largest
inventory during growth when reported. Later storage for linked
weights and measurement data can require more space.

A support can hit an integer indexing limit even with no state cap.
The solver checks estimates for specific allocations. The process
can also hold other tables, temporary objects, the input and the
Python runtime. Leave headroom and measure the peak before increasing
worker count. See [how workspace estimates work](#how-workspace-estimates-work)
for details of the estimates.

### A reference failure needs a physical decision

An isolated spin without a field has a degenerate ground state.
A high-field expansion based on its physical onsite term has no
unique vacuum. A larger budget cannot change that.

```python
free = glc.model()
site = free.add_spin(0.5)
try:
    glc.high_field(free, order=2).run(threads=1)
except ValueError as error:
    print(error)

split = glc.high_field(free, order=2, reference_fields={site: [0, 0, 2]})
split.add_excitations()
zero_field = split.run(threads=1)
print(zero_field.band_series([0]).coefficients)   # (2, -2, 0)
```

The independent reference field selects one vacuum at zero coupling.
The perturbation removes that field at $\lambda=1$. The gap then
vanishes as required for the free spin. Introducing a reference field
has changed the interpolation, so check its convergence separately.
For a [resonance between particle sectors](pairs.md#which-calculation-do-i-need),
first check which bare states have equal energy and whether the
requested sector can be continued at all.

## How workspace estimates work

Omit `max_states` to leave the count uncapped. An explicit value must be
a positive integer. Its meaning depends on how the solver represents states.

- For spin site graphs, the limit applies to the product of the indexed local
  dimensions. With a certified compact basis, product labels can span up to
  $2^{63}-1$ configurations. For example, nine sites with 16 levels each
  have $16^9$ possible labels. A calculation that visits only a few thousand
  configurations only needs matrix rows for those configurations.
  `largest_cluster_states` reports the largest number of rows actually used.
- Compact local and pair solvers count discovered states before final filtering.
  A tuple map can still work when the full product exceeds the rank range.

The usual explicit limit is `INT_MAX`. Compact numerical spin site requests
can supply a larger product cap up to the smaller of `INT64_MAX` and
`SIZE_MAX`. The same applies to the corresponding abstract site graphs.
An inconclusive reference check can require a full scan, which still needs
an indexable full basis. Sparse row and nonzero counts retain their own
32-bit limits. Raising a count cap never increases the workspace budget.

For shared cluster growth, the full support budget is available to
the inventory, including temporary worker storage. For independent
finite spin kernels the support and dense budgets are each divided by
the requested worker count. At 16 workers the default is 512 MiB per
worker for each, even when some workers are idle. Compact local discovery uses
at most one eighth of the worker's support budget and at most 128 MiB
for an optional direct lookup. Larger products use a tuple map.
Discovery checks each new row. Sparse matrices must also fit their
storage index type.

The dense spin estimate depends on the solver.

- Thermal traces count the required powers of each invariant sector
  after symmetry reduction. The full-matrix comparison checks assembly
  first. Named sources count the active derivatives in each block.
- The unitary comparison checks two complete matrix series and scratch
  space before converting the sparse perturbation.
- The isolated-pair solver checks the projected block and lower-sector
  wave history after restricting intermediate states.

[Local waves](#local-state-spaces-and-wave-storage) share
a workspace pool. Pair workers
have a separate batch target. [Rational arithmetic](accuracy.md#when-to-request-rational-arithmetic)
uses its own work and retained-data budgets. These estimates do not
include all simultaneous allocations in a process.

Continue to the [API reference](api.md) or return to the
[Python guide](../python-interface.md).
