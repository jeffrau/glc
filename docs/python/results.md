# Reading and reusing results

[Python guide](../python-interface.md) · [API index](api.md) · [Requests and native input](migration.md)

## Loading a result

Call `glc.Result.load("result.json")` to read a standard series, an NLCE
calculation or a plan. The file determines the result type. Loading a
result never starts a solver.

| Calculation | What to read after loading |
|---|---|
| Standard series | `r.describe()` summarizes the measurements and sectors. `r.series_names` lists the keys accepted by `r.series(name)`. |
| [Equilibrium NLCE](nlce.md#inspect-the-calculation) | `r.orders` labels the rows of `r.energy.values` (partial sums) and `r.energy.increments` (individual orders). `r.plan` gives the recorded plan. |
| [Equilibrium time correlations](nlce.md#equilibrium-time-correlations) | `r.time_correlation(a, b).at_order(n)` gives one complex value per time in `r.times` at a single temperature. |
| [Quench or diagonal ensemble](nlce-states.md) | `r.expectation(name).at_order(n)` returns the time series or a single dephased value in a one-element tuple. |
| [Spatial cuts](nlce-states.md#ground-state-cuts) | Use `r.entropy(index=2).at_order(n)` for ground-state entropy or `r.negativity.at_order(n)` for thermal logarithmic negativity. |
| [Strong coupling](strong-coupling.md) | `r.energy().series(index=i)` gives the series in the weak coupling at temperature index `i`. |
| [Thermal mutual information](renyi.md#thermal-mutual-information) | `r.series(2)` gives the second Rényi mutual information. |

Three experimental calculations require their own readers. With
`import glc.experimental as ex`, use `ex.CoupledResult.load(path)` for
[coupled spectra](experimental.md#working-with-a-saved-result),
`ex.GroundMomentsResult.load(path)` for [ground-state moments](ground-moments.md)
and `ex.RenyiResult.load(path)` for [ground-state Rényi series](renyi.md).

## What can I change after a run?

| Goal | Data to keep | Work after loading |
|---|---|---|
| Evaluate a heat capacity or fit an energy | Named series, variable, units and known order | Evaluate the polynomial or construct a fit. |
| Evaluate a new one-particle path | Hopping table, flavor list and cell geometry | Fourier transform, then solve for branches or diagonalize at a chosen coupling. |
| Combine polarizations | Complex transition amplitudes and source positions | Combine amplitudes before squaring. Individual intensities lose the interference terms. |
| Resolve a scattering continuum | Full pair interaction and hopping, plus pair amplitudes for weights | Solve the relative motion for the new path, radius and frequency grid. |
| Recover equal-time correlations | Saved static data for the required probes and pairs | Contract the stored coefficients. A source susceptibility alone is insufficient. |
| Analyze numerical cluster sums | Order increments on the original grid | [Transform the sequence](nlce.md#transform-a-saved-sequence) or compare orders on that grid. New temperatures or time samples require a new calculation. |
| Change the Hamiltonian, add a missing probe or raise the order | The input and any original grouping instructions | Run a new expansion. |

A live high-temperature series result can [start another calculation](response.md#when-does-a-query-start-a-calculation)
when a covariance is first requested. A loaded result only uses the
saved measurements. Request `calc.add_covariances()` before solving to
keep the full named equal-time data. Additional analysis calls return
their own objects. Calling `r.save` afterwards does not append new
momentum paths, fit tables or spectra to the original expansion.

## Save the physical site map

Run the examples on this page in sequence in an empty directory.
Take a spin-half chain with antiferromagnetic intradimer exchange 1
and interdimer exchange $0.2\lambda$. At order zero each dimer has
singlet energy $-3/4$ and a triplet gap of 1. We request equal-time
and dynamical $S^z$ measurements through third order.

```python
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
m = glc.model(cell, spin=0.5)
m.add_exchange(a, b, [0], 1)
m.add_exchange(b, a, [1], 0.2)
calc = glc.local_product(m, order=3, blocks=[[a, b]])
sz = {"z": glc.spin("z")}
calc.add_static_structure_factor(sz, momenta=[[0]])
calc.add_dynamical_structure_factor(sz)
result = calc.run(threads=1)
result.save("dimers.json")
```

The grouped calculation produces **two files**. Copy or rename them
together. For `data/run.json` the companion must be `data/run.json.sites.json`.

| File | Contents |
|---|---|
| `dimers.json` | Native result, including the compiled input, numerical coefficients, operator data and run metadata. |
| `dimers.json.sites.json` | Original cell, block origins, physical sites, images, constituent and exchange assignments, format and model digest. |

```python
r = glc.Result.load("dimers.json")
print(r.describe())
print(r.series_names)
entry = r.site_map()["sites"][1]
print(entry["index"], entry["block"], entry["constituent"], entry["image"])
corr = r.physical_correlation("z", 0, 1, [0])
print(corr[0])
```

Original site 1 belongs to block 0 as constituent 1 with image
`[0, 0, 0]`. The physical correlation starts at $-1/4$. Use original
site indices after loading. Live site handles belong to one model.
For a translated block the `image` entry records the constituent's
cell shift. `physical_correlation` handles that shift. A
[component index](correlations.md#real-space-pairs) in the compiled
problem can mean something different.

Each row in `site_map()["exchanges"]` gives the physical endpoints,
shift and compiled `target`. For an internal exchange the target lists
the part, block and index within that part. A
[split exchange](references.md#split-the-exchange-on-one-bond) with
two nonzero contributions has `target` for the reference and
`weak_target` for the perturbation.

`calc.run()` attaches this map for `blocks=`. Running
`glc.run(calc.request())` directly only supplies the native request.
A missing companion leaves the compiled spectrum available, but
`site_map()` then raises `ValueError`. Loading checks the companion's
format and model digest. The digest identifies the compiled model
only. Keep the original pair of files even when two runs share a
Hamiltonian. Saving an ungrouped result to a path with an existing
companion fails to prevent a stale association.

## The result mapping

```text
r.describe()
r.series(name)
r.site_map()
r.to_dict()
r.to_decimal_dict()
r.save(path)
glc.Result.load(path)
```

`r` implements the Python mapping interface. Check optional keys with
`"hopping" in r` or `r.get("dynamics")`. Treat the nested records as
read-only. `to_dict()` makes a deep copy of the main result. It excludes
the companion and live handles. To rerun an archived calculation,
extract the `input` field from that copy. Check the recorded options
before overriding anything.

```python
data = r.to_dict()
raw = data["series"]["energy_per_site"]
print(data["backend"], data["computed_order"])
print(raw["variable"], raw["normalization"], raw["known_order"])
print(raw["coefficients"])
print(r.energy_per_cell.coefficients)
print(r.coefficients_hex["energy_per_site"][0])
```

Additional fields depend
on the backend and options. In particular, an absent sector does not
mean a measured zero.

| Key or property | Interpretation |
|---|---|
| `input` | Native input, including effective overrides. Native spin records use `twice_spin`. |
| `backend`, `algorithm`, `worker_threads` | Actual solver and execution choices. See [timing and worker counts](performance.md#read-the-timings). |
| `computed_order`, `r.order` | Overall expansion order. Read each series' own `known_order` or `s.order` before combining it with another. |
| `series[name]` | Coefficients from power 0 through `known_order`, inclusive. Use `variable` and `normalization`. These are ordinary Taylor coefficients. |
| `r.energy`, `r.energy_per_cell` | Here the constants are $-3/8$ per physical spin and $-3/4$ per cell. Use per-cell quantities when a local basis has no physical spin count. |
| `r.to_decimal_dict()`, `s.coefficients_decimal` | Read [quad coefficients](accuracy.md#quadruple-precision) as decimal numbers before conversion to Python floats. |
| `r.coefficients_hex` | Map of named floating series to hexadecimal strings. `s.coefficients_hex` reads one tuple. This preserves the serialized values and cannot recover precision already lost in serialization. |
| `spatial_susceptibilities` | Saved [Kubo response](response.md#static-susceptibility-at-any-momentum) by component pair and displacement, through one power below the thermal order. |
| `static_structure` | Channels, components and saved equal-time information. The ordered pair and the displacement matter. See [basis phases](correlations.md#basis-phases). |
| `local_frames`, `excitation_flavors` | For local calculations, identify the retained levels on each block. Each flavor record gives `index`, `site_index` and `local_level`. A triplet on one block has three flavors. |

For saved results, inspect the fields actually present. In particular,
a saved energy series cannot reconstruct a discarded hopping table.

## Hopping and dynamical tensors

```python
hops = r.hopping
onsite = hops[0, 0, (0, 0, 0)]
print(onsite[0])
point, = r.spectrum([[1]], at=0)
triplet, = point.levels
print(point["q"], triplet.energy, triplet.bands)
weight = triplet.weight("z")
print(weight)
```

A hopping key `(a, b, delta)` means **row flavor, column flavor,
column cell minus row cell**. The displacement is a triple of integers,
including zeros on unused axes. The value is a tuple of coefficients
starting at power zero. The JSON list uses fields `a`, `b`, `delta` and
`coefficients`. Python decodes numerical entries as complex numbers.
Absent entries of a computed sparse table are zero through the known order.

The query uses $q=1$ in reciprocal cell units and $\lambda=0$.
The two spins are half a cell apart, so the source projects onto their
difference. The three equal energies have total weight $1/2$ per spin.
At $q=0$ the same singlet gives zero weight. Reciprocal translations can
change the source even when the band energies agree. `triplet.weight("z")`
sums the three bands once. For complex cross terms use the tensor records
below, where `group` is an entry of `point["degenerate_groups"]`.

| Record | Axes and interpretation |
|---|---|
| `r["bands"][i]` | Initial evaluation at momentum index `i`. The saved `lambda` is independent of a later `at=`. |
| `r["dynamics"]["probes"][i]` | Named components with positions and sparse transition amplitudes. In a transition, `a` is the excitation flavor and `b` indexes the source component. |
| `point["band_tensors"][b][i][j]` | Evaluated band `b` and ordered probe indices `i,j`. Decode the final `[real, imag]` pair with `complex(*value)`. |
| `group["summed_tensor"][i][j]` | Sum over the group's band indices. This remains meaningful under a basis rotation within a degenerate multiplet. |
| `point["total_tensor_series"][n][i][j]` | Coefficient of power `n` in the integrated one-particle tensor. The leading axis is power here, in contrast to the band axis above. |
| `point["probes"][i]["total_weight_series"]` | Scalar record for a diagonal intensity with its own `known_order`. |

Tensor fields require saved probes. For formal energies use
`r.band_branches(momenta)`. At a [folded band crossing](excitations.md#slopes-curvatures-and-crossings)
a single `branches` entry can have `multiplicity=2`,
`derivative_status="unresolved_crossing"` and no `slope`. Preserve the
missing derivative in an export.

## Pair interaction and source records

For a compact example take the [polarized XXZ chain](pairs.md#a-chain-with-an-exact-bound-state).
The Ising reference gives energy 3 to one flip, 6 to two distant flips
and 5 to adjacent flips. Use a bond source that creates an adjacent
pair with amplitude $1/2$.

```python
chain = glc.model(field=[0, 0, 2])
site = chain.add_spin(0.5)
bond = chain.cell.bond(site, site, [1])
chain.add_exchange(bond, [[-0.5, 0, 0], [0, -0.5, 0], [0, 0, -1]])
probe = glc.bond_operator(bond, [[1, 0, 0], [0, -1, 0], [0, 0, 0]])

def pair_request():
    return glc.ising(chain, axes={site: [0, 0, 1]}, algorithm="clusters", order=4)

pairs = pair_request()
pairs.add_two_particle()
pairs.add_dynamical_structure_factor({"D": probe})
full = pairs.run(threads=1)
pair = full.two_particle
adjacent = (0, 0, (1, 0, 0))
zero = (0, 0, 0)
v = pair.interaction[adjacent, adjacent, zero]
amplitude = pair.transitions[0][adjacent, 1, zero]
print(pair.order, pair.probes, v[0], amplitude[0])
```

Here `pair` is a `glc.TwoParticle`. Its interaction starts at $-1$.
The one-particle motion has already been subtracted.

| Field | Meaning |
|---|---|
| `pair.pair_types` | Unordered types `(a, b, relative)` with the second flavor's cell relative to the first. A local double, when allowed, uses zero separation on the same flavor. |
| `pair.flavor_blocks` | Owning block or site for each flavor. Two triplet flavors on the same dimer cannot both occupy it. |
| `pair.interaction[row, column, delta]` | Two pair types and the column anchor minus the row anchor. Native JSON uses integer indices into `pair_types`. |
| `pair.probes`, `pair.transitions[i]` | Names and one sparse mapping per probe. A key has the target pair type, source component index and displacement. Component 1 here is the bond following the single site component. |
| `pair.order` | Last known power in the interaction and transition tuples. Missing keys in each computed table vanish through this power. |
| `pair.double_occupancy`, `pair.particle_grading`, `pair.grading_warning` | Availability of local doubles, saved site frames and any warning about an explicit grading. See [sector definitions](sectors.md#how-spin-grading-works). |

### Full sector or isolated pole

```python
at_zero, = full.pair_bound_series([[0]])
shell, = at_zero["shells"]
pole, = at_zero.bound_states
print(shell["continuum"], pole.status, pole.energy.coefficients)
print(pole.weight("D").order, pole.weight("D").coefficients)

selected = pair_request()
selected.add_isolated_pair(bare_energy=5, momenta=[[0]])
selected.add_dynamical_structure_factor({"D": probe})
direct = selected.run(threads=1)
family, = direct.isolated_pair_series()
line, = family.bound_states
energy = line.energy
total = family.total_weight("D")
print(energy.coefficients, total.coefficients)
```

The single shell and single pole are specific to this example. In
general iterate over every shell and inspect `rejected` alongside
`poles`. The shell's continuum `[[6, 6]]` describes the leading splitting
problem. The [finite-coupling continuum](pairs.md#resolve-the-continuum)
acquires a width. Here the bound pole has $E=5-\lambda^2/4$ and
$W=1/4-\lambda^2/16$ through fourth order. Read `pole.weight("D").order` and
`pole.energy.order` separately. The raw pole dictionary records the
weight order as `tensor_order`.

An isolated request returns `direct.two_particle is None`.
`line.weight("D")` returns the weight series of that line alone. The low-level record
`direct["isolated_pair"]["momenta"]` retains the `series_key` for each
energy and `weight_series_keys` for the whole family's probe weights.
A new momentum requires a new isolated calculation. The full pair
result supports new paths and relative-motion solves.

## Exact records

```python
if glc.has_exact:
    cfg = glc.load_example("heisenberg_square", arithmetic="rational")
    exact = glc.run(cfg, order=4, symmetry=False, threads=1)
    exact.save("square-exact.json")
    restored = glc.Result.load("square-exact.json")
    logz = restored.log_partition()
    print(logz.coefficients_text)  # Reduced fractions ready for json.dump
    print(type(restored).__name__, logz.coefficients, logz.log_offset)
    print(logz.to_numeric().coefficients[0])
```

`Result.load` recognizes exact results with `arithmetic="rational"`
and `coefficient_encoding="reduced_fraction"`. An existing exact result
can be read without GMP. Computing one needs `glc.has_exact`. The JSON
coefficients are strings. `ExactResult.series(name)` returns an
`ExactSeries` of `Fraction` values. Use `coefficients_text` to write just
the coefficients as reduced strings, including trailing zeros. The
additive `log_offset` stays separate. For this spin-half example the
rational constant of $\log Z$ per site is zero and `log_offset`
is `(2, 1)`, meaning **add** $\log 2$. The second-order coefficient
is $3/16$. `to_numeric()` adds the offset and rounds to a `Series`.
Use [exact arithmetic](accuracy.md#check-the-coefficients-exactly)
until a numerical operation is needed.

For rational Ising excitations, `hopping` keeps rational coefficients.
`band_series` requires a scalar band and supported rational phase
cosines. `band_branches` and `spectrum` evaluate numerically after
conversion. The exact spectrum call has no `probes=` option.

Next, [translate an existing calculation](migration.md) or look up
[a method and its keywords](api.md).
