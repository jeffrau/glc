# Requests and native input

[Python guide](../python-interface.md) · [API index](api.md) · [Reading results](results.md)

Use Python dictionaries and native JSON to inspect, edit and save a calculation.

## Reusing requests

| What you have | How to use it |
|---|---|
| A packaged model name | `glc.load_example(name)` returns an editable input. |
| A calculation built in Python | `calc.request()` returns a fresh dictionary. `calc.run()` also retains the physical site handles and any grouping map. |
| A Python request dictionary | `glc.run(cfg)` computes the expansion. `glc.native_input(cfg)` converts it for saving. |
| An input JSON file from the CLI | `glc.run(path)` computes the expansion. `glc.symmetry(path)` inspects symmetries. |
| A completed result | `glc.Result.load(path)` [reads the saved data](results.md) without rerunning the calculation. |

The examples below use small orders. Run the blocks in order in a
fresh directory.

## Numerical cluster sums and state measurements

Use `glc.nlce` and a cluster scheme such as `glc.sites()` or `glc.bonds()`
for [equilibrium calculations](nlce.md). For [quenches and dephased
averages](nlce-states.md), pass a `glc.spin_product` or `glc.product_state`
to `glc.quench_nlce` or `glc.diagonal_ensemble_nlce`. For a spatial cut,
use `glc.renyi_entropy` on a ground-state calculation or `glc.log_negativity`
on a thermal calculation. The [perturbative Rényi series](renyi.md)
use `glc.experimental`.

## Edit and export an input

Use the spin-half square-lattice antiferromagnet with nearest-neighbor
exchange 1. Change the order, give the packaged source a name and
disable spatial reduction so the example also works without spglib.

```python
import json
import glc

print("heisenberg_square" in glc.example_names())
cfg = glc.load_example("heisenberg_square")
cfg["expansion"]["order"] = 4
cfg["observable"]["name"] = "z"
cfg["symmetry"] = {"enabled": False}
raw = glc.native_input(cfg)
print(cfg["model"]["sites"][0]["spin"], raw["model"]["sites"][0]["twice_spin"])
with open("square-input.json", "w") as output:
    json.dump(raw, output, indent=2)

from_mapping = glc.run(cfg, threads=1)
from_path = glc.run("square-input.json", threads=1)
print(from_path.susceptibility("z").coefficients)
print(from_mapping.heat_capacity().coefficients == from_path.heat_capacity().coefficients)
```

Both calls give $\chi=\beta/4-\beta^2/4+\beta^3/8$ through third order.
Heat capacity is known through fourth order. You can also pass
`square-input.json` to the [command-line executable](#run-a-calculation-from-the-command-line).

```text
glc.example_names()
glc.load_example(name, *, arithmetic=None)
glc.native_input(configuration)
```

`example_names()` returns sorted stems. `load_example` also accepts a
name ending in `.json`. It looks inside the installed package.
`native_input` takes a **complete mapping** and returns a JSON-ready
copy. It converts physical spins at each site or block constituent,
scalar $g$ values, array data and exact couplings as appropriate.

For a rational calculation use `load_example(name, arithmetic="rational")`
when first loading the example. This preserves decimal literals as
`Decimal`. For an existing native JSON input, pass its file path
directly. Parsing it first with the default `json.load` can turn
physical couplings into binary floats. Changing `arithmetic` afterwards
cannot recover the decimal input. See [rational inputs](accuracy.md#when-to-request-rational-arithmetic).

### Handwritten spin requests

For ordinary spin calculations, GLC rejects unknown fields in the
objects below. An error such as `unknown model.sites[1] key: onsit`
points to the second site. Use `onsite` there. The same model checks
apply when a spectrum calculation reads the input from a saved result.

GLC also checks the top level of a spin request and the fields in
`limits` and `symmetry`, even when symmetry is disabled. This includes
options passed to the Python calculation builders. To cap the number of
clusters in native JSON, use `"limits": {"max_clusters": 100000}`.
Omit the key or use `null` to rely on the [support memory budget](performance.md#diagnose-a-stopped-calculation).
In handwritten requests,
put `field` and `mu_b` in `model` and `order` in `expansion`. The optional
top-level `conventions` field can hold descriptive notes.

| Object | Native JSON fields |
|---|---|
| Model | `name`, `dimension`, `mu_b`, `field`, `lattice`, `sites`, `bonds` |
| Site | `twice_spin`, `position`, `g`, `onsite`, `field` |
| Bond | `a`, `b`, `delta`, `J` |
| Expansion | `kind`, `order`, `arithmetic`, `field_order`, `algorithm`, `excitations`, `excitation_levels`, `momenta`, `evaluate_at`, `reference_axes`, `reference_fields`, `reference_branch`, `auxiliary_field`, `two_particle`, `particle_grading`, `isolated_pair` |
| Spin or moment probe | `name`, `kind`, `direction`, `weights` |
| Bond probe | `name`, `kind`, `bond_indices`, one of `tensor`, `tensors` or `matrices` |
| Onsite probe | `name`, `kind`, `matrices` |

The expansion and arithmetic determine which combinations are supported.
For example, [following a formal Ising branch](references.md#ising-axes-and-a-longitudinal-shift)
requires a floating energy or expectation calculation.
To weight individual bonds or onsite operators, include the factors in
their tensors or matrices. Only spin and moment probes accept `weights`.

### Physical spin and tensor conventions

| Context | Spin $3/2$ |
|---|---|
| `m.add_spin`, `block.add_spin` or `spin_site` | `spin=1.5` or `spin=Fraction(3, 2)` |
| Python physical site dictionary | `{"spin": 1.5}` |
| Native JSON site | `{"twice_spin": 3}` |
| Irreducible spin tensor | `glc.spin_tensor(spin=1.5, rank=2, q=1)` |

Integer and half-integer spins have exact binary representations in
the supported range. Invalid fractions, booleans and near misses are
rejected before conversion. Use exactly one spin key per physical
site. The `spin` matrix on a symmetry operation has a separate meaning.

Specify physical spin by name, as in `glc.spin_tensor(spin=1, rank=2, q=2)`.

## From block requests to physical sites

The alternating chain has repeat distance 2, spins at Cartesian
positions 0 and 1, and exchanges 1 and $0.2\lambda$. In the direct
request builder the second spin is at fractional offset $1/2$.
The lattice argument contains all three embedding vectors, even
for a one-dimensional model.

```python
import glc

direct_rung = glc.Block()
u = direct_rung.add_spin(0.5, [0])
v = direct_rung.add_spin(0.5, [0.5])
direct_rung.add_exchange(u, v, J=1, part="H0")
direct = glc.Model(dimension=1, lattice=[[2, 0, 0], [0, 1, 0], [0, 0, 1]])
p = direct.add_site(direct_rung, [0])
direct.add_exchange(p[v], p[u], [1], J=0.2)
request = direct.request(order=3, excitations=True)
before = glc.run(request, threads=1)
print(direct.to_dict()["sites"][0]["spins"][1]["position"])
```

Here `direct.to_dict()` returns just the model. `direct.request(...)` adds
the expansion and optional measurements. A placement is a snapshot.
`p[v]` selects the second physical spin of that placed block.

The equivalent calculation with physical sites keeps the grouping
in the expansion. The second coordinate is now 1 because the
default unit cell accepts Cartesian positions.

```python
cell = glc.unit_cell([2])
a = cell.add_site([0])
b = cell.add_site([1])
m = glc.model(cell, spin=0.5)
strong = m.add_exchange(a, b, [0], j=1)
m.add_exchange(b, a, [1], j=0.2)
calc = glc.local_product(m, blocks=[[a, b]], strong=[strong], order=3)
calc.add_excitations()
after = calc.run(threads=1)
print(before.energy.coefficients)
print(after.energy.coefficients)
print(before.hopping == after.hopping)
print(after.site_map()["sites"][1]["position"])
```

Both calculations give $-3/8$ per spin at order zero and
$-0.001875$ at second order. The full hopping tables agree in this
common triplet frame. For independently chosen degenerate bases compare
[energies and summed tensors](excitations.md#degenerate-lines-and-neutron-weights).
The saved fractional position of the second spin is again $1/2$.

### Translating individual calls

| Direct builder | Physical-site builder |
|---|---|
| `glc.Model(dimension=..., lattice=..., field=..., mu_b=...)` | `glc.model(cell, field=..., mu_b=...)` with an empty cell for incremental construction. Set `coordinates="fractional"` on `glc.unit_cell` to keep fractional inputs. |
| `direct.add_spin(spin, position)` | `m.add_spin(spin, position)`, or populate the cell and use `spin=` or `sites=` on the model. |
| `direct.add_local(h0, operators, position, v=..., offsets=..., physical_spins=...)` | `m.add_local(...)` or `glc.local_space(...)`. Convert operator offsets as well as positions to the cell convention. |
| `glc.Block()`, `direct_rung.add_spin(...)` | Group physical spins as above, or use [`glc.block()`](references.md#a-reusable-block-template) and `block.add_spin(...)` to preserve the template. |
| `direct_rung.add_exchange(u, v, J=..., part="H0")` | `block.add_exchange(u, v, j=..., part="h0")`. Change `"V"` to `"v"` for weak internal links. With grouped sites, omitted `strong` includes all internal exchanges, `strong=[]` includes none. |
| `direct.add_site(direct_rung, position)` | `m.add_site(block, position)` returns a placement. Index with a constituent from that template. |
| `direct.add_exchange(a, b, shift, J=..., name=...)` | `m.add_exchange(a, b, shift, j=...)` returns an exchange handle. Keep it for `strong` or `bond_energy`. The lowercase method has no `name=` argument. |
| `direct.add_product(a, left, b, right, shift, coefficient=..., name=...)` | `m.add_product(a, left, b, right, shift, coefficient=...)`. Keep the direct form if downstream code needs explicit native link IDs. |
| `direct.request(kind=..., order=..., excitations=True, probes=...)` | Choose a constructor and call `calc.add_excitations()` and `calc.add_dynamical_structure_factor(mapping)`. Check `calc.describe()` and `calc.request()`. |
| `glc.run(direct.request(...))` | `calc.run(threads=..., progress=...)`. For special native options edit a copy of `calc.request()` and pass it to `glc.run`. |

In the direct builder `Model.request` defaults to `kind="local_product"`
and `order=4`. Additional expansion options enter `expansion`.
`probes` populates `dynamics.probes`. The arguments `observable`,
`observables`, `static_response`, `static_structure`, `symmetry` and
`limits` set top-level request fields. `wave_storage` sets
`limits["wave_storage"]`. Set storage in one place only.

For reference, these are the direct builder signatures. They take
fractional positions. Capitalization distinguishes the template
and model from `glc.block` and `glc.model`.

```text
glc.Model(dimension=1, *, name='local_model', lattice=None, field=None, mu_b=1)
glc.Block()
direct_rung.add_spin(spin, position=None, *, g=None, onsite=None, field=None)
direct_rung.add_exchange(a, b, J, *, part='H0')
direct.add_site(block, position=None)
direct.add_spin(spin, position=None, *, g=None, onsite=None, field=None)
direct.add_local(h0, operators, position=None, *, v=None, offsets=None, physical_spins=None)
direct.add_exchange(a, b, shift, J, *, name=None)
direct.add_product(a, left, b, right, shift, coefficient=1, *, name=None)
direct.to_dict()
direct.request(*, kind='local_product', order=4, limits=None, probes=None, observable=None, observables=None, static_response=None, static_structure=None, symmetry=None, wave_storage=None, **options)
glc.magnetic_moments(*, weights=None, prefix='M')
```

## Thermal response matrix

For a model with site-dependent $g$ tensors, request all three magnetic
moments together with a staggered spin. This example reuses the field,
sites and exchange tensors from the packaged anisotropic chain.

```python
import glc

chain = glc.load_example("anisotropic_chain")["model"]
m = glc.model(field=chain["field"])
a, b = [m.add_spin(**site) for site in chain["sites"]]
inside, outside = chain["bonds"]
m.add_exchange(a, b, [0], inside["J"])
m.add_exchange(b, a, [1], outside["J"])
calc = glc.high_temperature(m, order=6)
calc.add_observable({
    **glc.cartesian_moments(),
    "Lz": glc.spin("z", weights={a: 1, b: -1}),
})
r = calc.run(threads=1)
print(r.observable_names)
print(r.expectation("Mx").coefficients)
print(r.susceptibility("Lz").coefficients)
print(r.susceptibility("Mx", "Lz", per="cell").coefficients)
chi = r.susceptibility_tensor(["Mx", "My", "Mz"])
print([[s.evaluate(0.05) for s in row] for row in chi])
print(chi[0][1].pade(2, 2).evaluate(0.05))
```

The example keeps the packaged chain's field and distinct local $g$ matrices.
Order six gives $\log Z$, entropy and heat capacity through $\beta^6$,
and energy, expectations and susceptibilities through $\beta^5$.
Use `glc.cartesian_moments(site=a, prefix="A")` to select the
first spin. All names in a request must be unique.
For a direct request, `glc.magnetic_moments()` returns a list of
dictionaries for the `observables` key.

By default, `susceptibility_tensor()` includes every source in request order,
including any bond operators. Pass a sequence of names to select a submatrix.
Each entry is an ordinary `glc.Series` and supports Padé analysis and evaluation.
`r.save` and `glc.Result.load` preserve the source names. Normalization is per
physical spin unless `per="cell"` is requested. Use the latter for a raw
local basis without a physical spin count.

See the [guide to means and responses](response.md#selecting-means-and-responses),
the [spin and bond example](../../examples/python/thermal_response.py) and the
[composite ladder example](../../examples/python/local_thermal_response.py).

The corresponding direct input uses a list of source records.
Check the order of sources as well as the mixed response.

```python
direct_sources = glc.magnetic_moments()
direct_sources.append(dict(name="Lz", kind="spin", direction=[0, 0, 1], weights=[1, -1]))
direct_cfg = dict(model=chain, expansion=dict(kind="high_temperature", order=6),
                  observables=direct_sources)
direct_hot = glc.run(direct_cfg, threads=1)
print(direct_hot.observable_names == r.observable_names)
print(direct_hot.susceptibility("Mx", "Lz").coefficients == r.susceptibility("Mx", "Lz").coefficients)
```

The mixed response starts at $-0.0125\beta$ per spin. With
`per="cell"` the two spins in the basis give $-0.025\beta$ per cell.
A source list includes its names inside each record. In a builder
mapping the keys supply those names.

## From literal keys to accessors

| Direct lookup or edit | Python equivalent |
|---|---|
| `r.series("energy_per_site")` | `r.energy` |
| `r.series("heat_capacity_over_kB_per_cell")` | `r.heat_capacity(per="cell")` |
| `r.series("entropy_over_kB_per_site")` | `r.entropy()` |
| `r.series("log_partition_per_site")` | `r.log_partition()` |
| A named thermal source or derivative | `r.expectation("z")`, `r.susceptibility("z")`, `r.susceptibility("x", "z")` |
| A zero-temperature static field derivative | Use `r.static_response().susceptibility` or the original `r.series("susceptibility_per_site")`. The named `r.susceptibility(name)` method requires a thermal source. |
| `bond_indices` and `tensors` on an existing physical source | [`glc.bond_operator(bonds, tensors=...)`](observables.md#bond-order-and-exchange-energy) in the supplied link order. |
| Reading `r["hopping"]` records by hand | [`r.hopping[row, column, delta]`](results.md#hopping-and-dynamical-tensors) |

Use `r.series_names` to find the series stored in a result.

### Reading saved pair data

For a full calculation, use `r = glc.Result.load("result.json")` and
the [pair result methods](api.md#pair-results). If the file contains
several full calculations, pass each decoded result dictionary to
`glc.Result`. Both routes reuse the saved expansion.

If you saved just one momentum record, choose the class by the method
that produced it. Here `record` is the decoded JSON dictionary.

| Original method | Restore one point | Read a named probe |
|---|---|---|
| `pair_spectrum` | `point = glc.pairs.PairSpectrum(record)` | `point.total_weight(name)` or `level.weight(name)` for a member of `point.levels` |
| `pair_bound_series` | `point = glc.pairs.PairBoundSeries(record)` | `pole.weight(name).coefficients` for a member of `point.poles` |
| `pair_weight_series` | `point = glc.pairs.PairWeightSeries(record)` | `point.total_weight(name).coefficients` |

Choose `name` from `point.probes`. A directly selected family needs
the parent result for its series and probe names. Read it with
`r.isolated_pair_series()`.

The dictionary fields remain available for complex cross-channel
tensors, individual box energies and convergence checks. For a resolved
multiplet, `level.weight(name)` already sums all its members.

### Internal exchange in both parts of a block

For a native request with the same pair in `internal_bonds` and
`weak_bonds`, first orient both matrices the same way. Transpose the
second matrix if its endpoints are reversed. Pass their sum to `m.add_exchange` once and select the reference part
with [`reference_exchanges={term: J0}`](references.md#split-the-exchange-on-one-bond).
For a reusable `glc.block`, pass the two matrices separately with
`part="h0"` and `part="v"`. Both approaches preserve the original
expansion about $\lambda=0$.

## Run a calculation from the command line

The command-line executable reads native JSON. You can use it without
Python. Start in the root of the source checkout with the
[build prerequisites](getting-started.md#install-the-prerequisites) installed.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target glc
./build/glc run examples/native/heisenberg_square.json --order 4 --no-symmetry > square.json
```

`run` writes the result as JSON to standard output and progress to standard
error. The flags select fourth order and turn off spatial reduction, so this
example also works without spglib. To use your own input, replace the model
path with the path to [the exported JSON](#edit-and-export-an-input).

The result contains several series. Select the heat capacity per site by its
key and evaluate a $[2/2]$ Padé fit at $\beta J=0.2$.

```sh
./build/glc pade square.json 2 2 --series heat_capacity_over_kB_per_site --at 0.2
```

The `value` field is about 0.0161725 in units of $k_B$. Only `run` computes
the expansion. The fit reads the coefficients in `square.json`.
[Compare other degrees and orders](extrapolation.md#compare-degrees-and-orders)
before drawing a physical conclusion.

For a one-particle calculation, save the hopping amplitudes once. Use
`spectrum` to evaluate the energies at a coupling and `band-series` to
get their coefficients. Quote the momentum list so the shell passes it
as one JSON argument.

```sh
./build/glc run examples/native/tfim_chain_dynamics.json --order 4 --no-symmetry > chain.json
./build/glc spectrum chain.json --momenta '[[0],[0.5]]' --at 0.2
./build/glc band-series chain.json --momenta '[[0],[0.5]]'
```

The first energy at $q=0$ is 1.6. Its series starts with $2-2\lambda$.
Use `./build/glc --help` for all commands. In Python, open either output
of `run` with [`glc.Result.load`](results.md#loading-a-result).

## CLI coverage in Python

| CLI operation | Public Python entry point |
|---|---|
| `run`, `symmetry`, `symmetry --internal` | `glc.run(config)`, `glc.symmetry(config)`, `glc.symmetry(config, internal=True)` |
| `spectrum`, `band-series` | `result.spectrum(momenta)`, `result.band_branches(momenta)` |
| `pair-weights` | `result.pair_weight_series(momenta)` |
| `pair-spectrum`, `pair-bound-series` | `result.pair_spectrum(momenta, cutoff=...)`, `result.pair_bound_series(momenta)` |
| `pade`, `pade --dlog` | `s.pade(m, n)`, `s.dlog_pade(m, n)` |
| `pade --diagnostics`, `pade-analysis` | `fit.pole_diagnostics()`, `fit.select_pole(...)`, `s.pade_analysis(...)` |
| `pade-table`, `ida-table` | `s.pade_table(...)`, `s.ida_table(...)` |

Here `result` can come from `glc.Result.load(path)` and `s` from
`result.series(name)`. For rational input, call `to_numeric()` on the
exact series before fitting. The CLI flags `--no-pruning` and `--no-cache`
correspond to `selection_rules=False` and `kernel_cache_bytes=0` in the
input's `limits` dictionary.

See the [example catalogue](../../examples/python/README.md) for scripts
which build a model, load a packaged input or analyze a saved result.
