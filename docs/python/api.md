# 6. Python API reference

[Python guide](../python-interface.md) · [Saved results](results.md) · [Native input](migration.md) · [Example catalogue](../../examples/python/README.md)

Import the package with `import glc`. Start with a physical model, choose
a calculation and add measurements before calling `calc.run()`. Check
[which expansions support each observable](observables.md#which-expansions-support-it)
when combining requests.

| Looking for | Go to |
|---|---|
| A function, type or build flag | [Module index](#module-index) |
| An argument or option | [Keyword index](#keyword-index) |
| A geometry or model method | [Cells and links](#cells-and-links) · [Hamiltonians](#hamiltonians) |
| A measurement to request | [Calculations](#calculations) |
| A method on a completed calculation | [Results](#results) · [Pair results](#pair-results) · [Real-space correlations](correlations.md#real-space-pairs) · [Two-particle records](results.md#pair-interaction-and-source-records) |
| A numerical cluster sum | [NLCE calculations and results](#numerical-cluster-sums) |
| An experimental solver | [Experimental calculations](#experimental-calculations) |
| A mathematical operation | [Coefficient types](#coefficient-types) · [Fit objects](#fit-objects) |
| A direct builder or a CLI command | [Direct builders](migration.md#translating-individual-calls) · [Run the CLI](migration.md#run-a-calculation-from-the-command-line) · [Python equivalents](migration.md#cli-coverage-in-python) |

In signatures, arguments after a bare `*` must be passed by name.
The names `cell`, `m`, `calc`, `r` and `s` below are ordinary Python
variables. This example creates all five. A spin half in a unit
field has an excitation energy of 1 at every momentum.

```python
import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
m = glc.model(cell, spin=0.5, field=[0, 0, 1])
calc = glc.high_field(m, order=2)
calc.add_excitations()
r = calc.run(threads=1)
s = r.band_series([0])
print(s.coefficients)                 # (1.0, 0.0, 0.0)
```

## Module index

| Public name | Purpose |
|---|---|
| [`glc.as_classical`](classical.md#convert-an-existing-quantum-model) | Convert a quantum spin model to unit vectors with a chosen spin space at each site. |
| [`glc.as_classical_heisenberg`](classical.md#convert-an-existing-quantum-model) | Convert all spins to unit vectors on the sphere. |
| [`glc.as_classical_ising`](classical.md#convert-an-existing-quantum-model) | Convert all spins to signs along specified axes. |
| [`glc.as_classical_planar`](classical.md#convert-an-existing-quantum-model) | Constrain the converted spins to specified planes. |
| [`glc.block`](references.md#a-reusable-block-template) | Make a reusable spin block with strong and weak internal exchanges. |
| [`glc.Block`](migration.md#from-block-requests-to-physical-sites) | Block template for explicit requests. |
| [`glc.bond_energy`](observables.md#bond-order-and-exchange-energy) | Measure the exchange terms, including their couplings. |
| [`glc.bond_operator`](observables.md#bond-order-and-exchange-energy) | Specify one tensor or a separate tensor per oriented bond. |
| [`glc.bonds`](nlce.md#choose-what-grows) | Grow connected bonds from an isolated-site baseline. |
| [`glc.cartesian_moments`](migration.md#thermal-response-matrix) | Build a named mapping of the three magnetic moment components. |
| [`glc.cartesian_spins`](correlations.md#real-space-pairs) | Build a named mapping of the three Cartesian spin components. |
| [`glc.cells`](nlce.md#choose-what-grows) | Grow connected whole translation cells. |
| [`glc.classical_heisenberg`](classical.md#choose-a-spin-space) | Use unit vectors on the sphere. |
| [`glc.classical_ising`](classical.md#choose-a-spin-space) | Use signs along an axis. |
| [`glc.classical_planar`](classical.md#choose-a-spin-space) | Use unit vectors in a plane. |
| [`glc.classical_spin`](classical.md#choose-a-spin-space) | Choose the component count and embedding of a unit spin. |
| [`glc.ComplexSeries`](#coefficient-types) | Represent complex coefficients and evaluate real and imaginary parts separately. |
| [`glc.components`](observables.md#operators-on-general-local-spaces) | Combine named local and product terms into one probe. |
| [`glc.cylinder`](hamiltonians.md#infinite-cylinders) | Wrap a layer, keeping translation along the cylinder axis. |
| [`glc.diagonal_ensemble_nlce`](nlce-states.md#diagonal-ensemble) | Dephase a product state by energy eigenspace on each cluster. |
| [`glc.DiagonalEnsembleResult`](nlce-states.md#diagonal-ensemble) | Read dephased means and the energy resolution used. |
| [`glc.differential_approximant`](extrapolation.md#integrated-differential-approximants) | Fit an inhomogeneous first-order differential equation. |
| [`glc.DifferentialApproximant`](#fit-objects) | Inspect the equation, its singularities and its numerical solution. |
| [`glc.dlog_pade`](extrapolation.md#locate-a-zero-with-dlog-padé) | Fit the logarithmic derivative and estimate an exponent. |
| [`glc.entropy_energy_series`](accuracy.md#entropy-continuation) | Re-expand the entropy in energy from the log partition function. |
| [`glc.entropy_pade`](accuracy.md#compare-at-fixed-temperature) | Fit the regularizer and obtain a parametric thermodynamic curve. |
| [`glc.entropy_regularizer`](accuracy.md#entropy-continuation) | Form the regularized series for a given ground energy and exponent. |
| [`glc.EntropyContinuation`](#fit-objects) | Evaluate thermodynamic quantities as functions of the energy. |
| [`glc.euler`](extrapolation.md#euler-and-wynn-transformations) | Transform a tail of signed increments. |
| [`glc.euler_table`](extrapolation.md#euler-and-wynn-transformations) | Compare tail starts and final orders. |
| [`glc.ExactResult`](results.md#exact-records) | Read rational series, exact hopping and their metadata. |
| [`glc.ExactSeries`](results.md#exact-records) | Keep fractions and an optional logarithmic constant until conversion. |
| [`glc.example_names`](migration.md#edit-and-export-an-input) | List the installed input configurations. |
| [`glc.frequency_moments`](frequency-moments.md) | Compute ordered moments of the spectrum at infinite temperature. |
| [`glc.has_exact`](getting-started.md#install-and-check-the-package) | Check whether GMP rational calculations are available. |
| [`glc.has_nlce_cuda`](nlce.md#optional-cuda-eigensolvers-and-measurements) | Check for compiled CUDA support in thermal NLCE. |
| [`glc.has_nlce_mkl`](nlce.md#optional-onemkl-eigensolvers) | Check for double-precision real and complex oneMKL eigensolvers in thermal NLCE. |
| [`glc.has_openmp`](performance.md#read-the-timings) | Check whether the extension supports worker teams. |
| [`glc.has_quad`](accuracy.md#quadruple-precision) | Check whether binary128 calculations are available. |
| [`glc.has_spglib`](performance.md#check-the-symmetry-action) | Check whether spatial symmetry discovery is available. |
| [`glc.has_xdiag`](nlce.md#optional-xdiag-solver) | Check whether ground-state NLCE can use XDiag. |
| [`glc.high_field`](references.md#high-field-expansion) | Expand about physical onsite terms or independent reference fields. |
| [`glc.high_temperature`](references.md#high-temperature-expansion) | Compute thermal traces in powers of inverse temperature. |
| [`glc.ida_table`](extrapolation.md#integrated-differential-approximants) | Compare several differential approximants at a point. |
| [`glc.ising`](references.md#ising-expansion) | Expand about the diagonal Hamiltonian in chosen spin frames. |
| [`glc.load_example`](migration.md#edit-and-export-an-input) | Read a packaged input into an editable Python dictionary. |
| [`glc.local_product`](references.md#local-product-expansion) | Expand about independent finite systems, optionally grouping physical spins. |
| [`glc.local_space`](hamiltonians.md#finite-matrix-spaces) | Specify local matrices, named operators and offsets. |
| [`glc.log_negativity`](nlce-states.md#thermal-logarithmic-negativity) | Calculate logarithmic negativity across spatial cuts at each temperature. |
| [`glc.magnetic_moments`](migration.md#thermal-response-matrix) | Obtain the list of source records for a direct request. |
| [`glc.model`](#hamiltonians) | Build the physical Hamiltonian independently of the expansion. |
| [`glc.Model`](migration.md#translating-individual-calls) | Construct an explicit local request with fractional coordinates. |
| [`glc.moment`](observables.md#spin-and-magnetic-moment) | Project the magnetic moment, including local g tensors and the magnetic factor. |
| [`glc.native_input`](migration.md#edit-and-export-an-input) | Convert a complete request into a JSON-ready native dictionary. |
| [`glc.neighbour_classes`](hamiltonians.md#choose-bonds-by-displacement-or-distance) | Split a shell into spatial orbits with spglib. |
| [`glc.neighbours`](hamiltonians.md#choose-bonds-by-displacement-or-distance) | List each link in a distance shell once per cell. |
| [`glc.nlce`](nlce.md#a-first-calculation) | Calculate thermal or ground-state observables on open quantum clusters. |
| [`glc.nlce_cuda_available`](nlce.md#optional-cuda-eigensolvers-and-measurements) | Check for the CUDA libraries and a visible GPU at runtime. |
| [`glc.NLCEEntanglement`](nlce-states.md#ground-state-cuts) | Read entropy increments and partial sums by index and cluster order. |
| [`glc.NLCELogNegativity`](nlce-states.md#thermal-logarithmic-negativity) | Read negativity increments and partial sums by temperature and cluster order. |
| [`glc.NLCEPlan`](nlce.md#inspect-the-calculation) | Read cluster counts and workspace estimates by order. |
| [`glc.NLCEResult`](nlce.md#inspect-the-calculation) | Read numerical increments, partial sums and the recorded plan. |
| [`glc.onsite`](observables.md#spin-and-magnetic-moment) | Supply onsite probe matrices or spin polynomials. |
| [`glc.operator`](observables.md#operators-on-general-local-spaces) | Select a named single-site operator. |
| [`glc.pade`](extrapolation.md#fit-one-rational-function) | Construct a rational approximant of given degrees. |
| [`glc.Pade`](#fit-objects) | Read a fitted rational function and diagnose its poles. |
| [`glc.pade_analysis`](extrapolation.md#compare-degrees-and-orders) | Track poles across degrees and orders and check consensus. |
| [`glc.pade_residue`](extrapolation.md#leading-powers-and-residues) | Evaluate the signed residue at a simple pole. |
| [`glc.pade_table`](extrapolation.md#screen-a-table-before-quoting-a-value) | Inspect accepted and rejected fits and their evaluation flags. |
| [`glc.product`](observables.md#operators-on-general-local-spaces) | Define a product of two named operators on an oriented link. |
| [`glc.product_state`](nlce-states.md#quench-from-a-product-state) | Prepare a product of local kets in cell order. |
| [`glc.quench_nlce`](nlce-states.md#quench-from-a-product-state) | Evolve a product state on open clusters at specified times. |
| [`glc.QuenchResult`](nlce-states.md#quench-from-a-product-state) | Read time-dependent expectations and energy by cluster order. |
| [`glc.rectangles`](nlce.md#choose-what-grows) | Use open boxes ordered by volume, extent or arithmetic order. |
| [`glc.renyi_entropy`](nlce-states.md#ground-state-cuts) | Calculate spatial Rényi or von Neumann entropies from ground-state NLCE. |
| [`glc.Result`](results.md#the-result-mapping) | Read, save and analyze a completed expansion. |
| [`glc.run`](migration.md#edit-and-export-an-input) | Solve from a dictionary or input path, optionally overriding options. |
| [`glc.Series`](accuracy.md#arithmetic-with-a-known-order) | Build a floating Taylor series with a known truncation order. |
| [`glc.simplices`](nlce.md#triangles-tetrahedra-and-custom-groups) | Identify complete groups of linked sites, such as triangles and tetrahedra. |
| [`glc.sites`](nlce.md#choose-what-grows) | Grow connected model sites with all internal interactions. |
| [`glc.spin`](observables.md#spin-and-magnetic-moment) | Project onto a Cartesian axis or vector, optionally with `site=` or `weights=`. |
| [`glc.spin_components`](hamiltonians.md#build-onsite-spin-polynomials) | Build real spin polynomials with fully symmetrized quantum matrices. |
| [`glc.spin_multipoles`](performance.md#inspect-an-onsite-anisotropy) | Decompose an onsite operator by irreducible rank and component. |
| [`glc.spin_product`](nlce-states.md#quench-from-a-product-state) | Prepare spin-coherent states from one direction or one per spin. |
| [`glc.spin_site`](hamiltonians.md#mix-a-spin-with-a-three-level-site) | Specify one physical spin and its local tensors. |
| [`glc.spin_tensor`](hamiltonians.md#construct-higher-rank-onsite-operators) | Construct a normalized irreducible tensor for a physical spin. |
| [`glc.supercell`](references.md#when-the-covering-has-a-larger-period) | Enlarge the translation cell and obtain an image lookup function. |
| [`glc.symmetry`](performance.md#check-the-symmetry-action) | Inspect verified operations and rejected candidates for a request. |
| [`glc.tiles`](nlce.md#triangles-tetrahedra-and-custom-groups) | Find all occurrences of a seed pattern. |
| [`glc.TwoParticle`](results.md#pair-interaction-and-source-records) | Read the irreducible pair interaction, transition amplitudes and grades. |
| [`glc.unit`](nlce.md#triangles-tetrahedra-and-custom-groups) | Specify a cluster building block by its placed links. |
| [`glc.unit_cell`](#cells-and-links) | Define primitive vectors, dimension, coordinates and basis sites. |
| [`glc.units`](nlce.md#triangles-tetrahedra-and-custom-groups) | Grow clusters from a family of building blocks. |
| [`glc.wynn`](extrapolation.md#euler-and-wynn-transformations) | Apply the epsilon algorithm to partial sums. |
| [`glc.wynn_table`](extrapolation.md#euler-and-wynn-transformations) | Inspect windows, cycles and singular denominators. |

## Cells and links

[Constructor signatures](hamiltonians.md#constructor-signatures) · [Coordinates](hamiltonians.md#the-cell-fixes-the-translation-convention) · [Shells](hamiltonians.md#choose-bonds-by-displacement-or-distance)

```text
cell.add_site(position, *, label=None)
cell.bond(a, b, shift)
cell.neighbours(shell=1, *, tolerance=1e-08)
cell.fractional(position)
cell.cartesian(fractional)
cell.reciprocal_vector(momentum)
site.at(shift)
bond.reversed()
```

| Object | Fields and conventions |
|---|---|
| `cell` | `lattice` contains embedding vectors as rows. `dimension` counts periodic axes. `coordinates` selects the position input convention. `sites` retains insertion order. |
| `site` | `index` is zero-based. `position` is stored in fractional coordinates. `label` distinguishes species for symmetry searches. Use handles from the same cell. |
| `site.at(shift)` | A translated image with `site` and `shift`. This does not add a basis site. |
| `bond` | The second site `b` is shifted relative to `a` by an integer `shift`. `vector` is Cartesian and `length` is its norm. `key` identifies the link in either orientation. |
| Spatial orbit | `representative`, `members` and `length` describe equivalent links before couplings or a reference restrict the symmetry. |
| `tube = glc.cylinder(m, axis=T, wrap=C)` | Use `tube.model` with any compatible calculation. Translate sites with `tube.locate`, tile data with `tube.repeat` and transform momenta with `tube.momentum`. |
| `larger, image = glc.supercell(m, repeats)` | Call `image(site, shift)` with an original site and a translation inside the repeated cell to locate its image. |

Positions use the selected convention on input. `cell.fractional`
converts a position **from that convention**, so fractional inputs
pass through unchanged. `cell.cartesian` always takes fractions.
`reciprocal_vector` converts reciprocal lattice units to a Cartesian
wavevector including $2\pi$. The lattice translations in a shift
are always integers.

## Hamiltonians

[Spin models](hamiltonians.md#spins-fields-and-anisotropy) · [Swim](hamiltonians.md#exchange-models-with-swim) · [Matrix sites](hamiltonians.md#finite-matrix-spaces) · [Block templates](references.md#a-reusable-block-template)

```text
glc.model.from_swim(model, *, spin)
m.spin_model_data()
m.add_site(spec, position=(0,))
m.add_spin(spin, position=(0,), *, g=None, onsite=None, field=None)
m.add_local(h0, operators, position=(0,), *, v=None, offsets=None, physical_spins=None)
m.set_g(a, g)
m.set_field(a, field)
m.set_onsite(a, h)
m.get_onsite(a)
glc.spin_components(n=3)
glc.spin_tensor(*, spin, rank, q)
block.add_spin(spin, position=None, *, g=None, onsite=None, field=None)
block.add_exchange(left, right, j, *, part='h0')
```

With a populated `m.cell`, assign every site at construction. With
an empty cell add sites through the model. `add_spin` and `add_local`
return site handles. `add_site` accepts a spin or matrix specification
or a block template. For the latter it returns a placement. Use
`placement[constituent]` to select a physical spin for an exchange.
Change single-site properties before making the calculation.

### Interaction overloads

| Form | Argument interpretation |
|---|---|
| `m.add_exchange(a, b, shift, j)` | Physical endpoints and the cell shift of `b`. |
| `m.add_exchange(bond, j)` | One oriented link. Reversal transposes the tensor for the same physical interaction. |
| `m.add_exchange(bonds, j)` | One shared scalar or tensor on a collection. Use a loop for link-dependent couplings. |
| `m.add_product(a, left, b, right, shift, coefficient)` | Select named operators on two sites, with `b` translated by `shift`. |
| `m.add_product(bonds, left, right, coefficient)` | Use one link or a collection, keeping the named factors in the supplied order. |

The final argument can be positional or supplied as `j=` or
`coefficient=`. The exchange is required. A product defaults to
coefficient 1. An exchange returns one term handle for endpoints or
one bond and a tuple for a collection, even a one-element collection.
Keep those handles for `strong=`, `reference_exchanges=` or `glc.bond_energy`. The product
method adds terms in place and returns `None`. For a measurement use
`glc.product` to construct a probe. Include the adjoint of a
non-Hermitian interaction when needed to make the Hamiltonian Hermitian.

## Calculations

The four [perturbative expansion constructors](references.md#which-constructor-fits-the-model)
return a calculation with a snapshot of the model. Add measurements
before `calc.run()`. Energy is automatic. Some requests imply additional
[excitation sectors](excitations.md).

| Method | Effect and result |
|---|---|
| [`calc.add_observable`](observables.md#source-names-and-combinations) | Accepts `(name, op)` or a mapping. Read expectations and thermal source derivatives. |
| [`calc.add_static_response`](response.md#ground-state-derivatives) | Request an energy derivative at zero temperature. Read its named series. |
| [`calc.add_cumulants`](response.md#equal-time-cumulants) | Request connected equal-time cumulants of translated onsite sums. |
| [`calc.add_covariances`](response.md#when-does-a-query-start-a-calculation) | Save equal-time data for named thermal sources. |
| [`calc.add_expectation`](response.md#selecting-means-and-responses) | Request just the mean of one or more thermal operators. |
| [`calc.add_susceptibility`](response.md#selecting-means-and-responses) | Add one diagonal or mixed response by name. |
| [`calc.add_quantum_fisher_information`](frequency-moments.md#quantum-fisher-information) | Expand the unitary Fisher matrix. Read with `qfi` and `qfi_at`. |
| [`calc.add_frequency_moments`](frequency-moments.md#thermal-series) | Expand chosen spectral moments through the full thermal order. Read with `frequency_moment` and `frequency_moment_at`. |
| [`calc.add_static_structure_factor`](response.md#ordered-products) | Choose explicit equal-time probes and optional pairs and momenta. |
| [`calc.add_excitations`](excitations.md#a-magnon-on-a-polarized-chain) | Retain one-particle hopping. |
| [`calc.add_dynamical_structure_factor`](excitations.md#dynamical-structure-factor) | Retain transition amplitudes. Requests one particle if no sector was selected. |
| [`calc.add_two_particle`](pairs.md#what-glc-stores) | Retain the one-particle sector and irreducible pair interaction. |
| [`calc.add_isolated_pair`](pairs.md#select-one-family-directly) | Select one family by bare energy at specified momenta. |
| [`calc.describe`](references.md#inspect-the-calculation-and-control-its-cost) | Return a readable plan. |
| [`calc.request`](migration.md#edit-and-export-an-input) | Return an editable copy of the input. |
| [`calc.site_map`](results.md#save-the-physical-site-map) | Inspect physical sites, images and compiled assignments. |
| [`calc.run`](performance.md#establish-a-control-calculation) | Compute and return a `Result` or `ExactResult`. |

## Numerical cluster sums

Use `glc.nlce(m, temperatures=grid, order=n)` for an equilibrium
calculation. Set `ground_state=True` in place of the grid for the ground
state. By default order counts sites. Use `expansion=` to choose
[what grows](nlce.md#choose-what-grows) and `symmetry=` to specify
[lattice and spin rotations](nlce.md#inferred-spin-space-rotations).

| Task | Request or read |
|---|---|
| [Estimate the cost](nlce.md#inspect-the-calculation) | `calc.plan()` enumerates clusters. After the solve, `r.plan.orders` reads the recorded counts. |
| [Read a partial sum](nlce.md#a-first-calculation) | `r.energy.at_order(n)` gives one value per temperature. `r.energy.increments` gives the contributions of individual orders. Use `r.energy_per_cell` for a cell. |
| [Sweep a conserved source](nlce.md#sweep-a-conserved-charge) | After adding a named observable, use `calc.set_charge_sweep(name, shifts)` for $H-xQ$. Read `r.charge_shifts` alongside `r.temperatures`. |
| Thermal quantities | `r.heat_capacity()`, `r.entropy()` and `r.log_partition()` return grids with the same order and temperature axes. |
| [Measure a mean or response](nlce.md#measurements) | `calc.add_observable(name, op)` requests both. Read `r.expectation(name)` and `r.susceptibility(name)`. Use `calc.add_expectation(name, op)` for a mean alone. |
| Connected correlations | Request `calc.add_static_structure_factor(probes)`. Read `r.connected_correlation(a, b, delta)`, `r.variance(a, momentum=q)` or `r.covariance(a, b, momentum=q)`. |
| [Equilibrium dynamics](nlce.md#equilibrium-time-correlations) | At one temperature use `calc.add_time_correlations(probes, times=times, pairs=pairs)`. The columns of `r.time_correlation(a, b)` follow the time grid at zero momentum. |
| [Control resource use](nlce.md#limits-and-solver-options) | Pass `limits` to `glc.nlce`. Use `max_support_workspace_bytes` for the inventory and `max_local_workspace_bytes` for diagonalization and measurements. |
| [Transform a sequence](nlce.md#transform-a-saved-sequence) | Use `r.energy.wynn(cycles=1)`, `r.energy.euler(start=4)` or `r.energy.pade(2, 2)`. Read `.at_order(n)` on the transformed grid. |
| [Time evolution and dephasing](nlce-states.md) | Start with `glc.quench_nlce` or `glc.diagonal_ensemble_nlce` and a product state. Add expectations before running. |
| [Spatial cuts](nlce-states.md#ground-state-cuts) | Pass a calculation without measurements to `glc.renyi_entropy` for a ground state or `glc.log_negativity` for a thermal grid. |

## Experimental calculations

These functions live in `glc.experimental`. Their interfaces and file
formats may change. The [result guide](results.md#loading-a-result)
lists the corresponding readers.

| Function | Input and result |
|---|---|
| [`strong_coupling`](strong-coupling.md) | Choose `temperatures` or `betas` and a block partition. Add one source for a mean and static susceptibility. On `StrongCouplingResult`, `r.energy().series(index=i)` selects one temperature and `r.energy().evaluate(1)` sums the series at every temperature. The default is per cell. |
| [`renormalized_high_temperature`](classical.md#choosing-a-classical-solver) | Compatibility wrapper for classical vertex renormalization. Prefer `glc.high_temperature` with `algorithm="renormalized"`. |
| [`frequency_moments`](ground-moments.md) | Pass a ground-state calculation, probes and `powers`. Read `frequency_moment` or `frequency_moment_at` on `GroundMomentsResult`. |
| [`renyi_entropy`](renyi.md) | Pass a ground-state series calculation and cut planes. Read `RenyiResult.series(index)` for an integer index of at least two. |
| [`renyi_mutual_information`](renyi.md#thermal-mutual-information) | Pass a high-temperature calculation and cut planes. Read `ThermalRenyiResult.series(index)`. |
| [`coupled`](experimental.md) | Combine one- and two-particle sectors. `CoupledResult.spectrum` accepts the same solver options as `pair_spectrum`. |
| [`pair_green`](pairs.md#projected-green-function) | Compatibility wrapper for `solver="green"` on ordinary and coupled results. |

## Results

For a standard series, `r` is a [mapping over the saved data](results.md#the-result-mapping).
The following names include properties as well as methods. Check
`r.describe()` before requesting an optional quantity.

```text
r.heat_capacity(*, per='site')
r.entropy(*, per='site')
r.log_partition(*, per='site')
```

| Accessors on `r` | What to read |
|---|---|
| `describe()`, `series_names`, `series(name)`, `order`, `coefficients_hex` | [Metadata and known powers](results.md#the-result-mapping) |
| `save(path)`, `glc.Result.load(path)`, `to_dict()`, `to_decimal_dict()`, `site_map()` | [Files and grouped spins](results.md#save-the-physical-site-map) |
| `energy`, `energy_per_cell`, `heat_capacity()`, `entropy()`, `log_partition()` | [Thermal orders and units](observables.md#normalization-and-known-order) |
| `field_derivative(name, order, *, per="site")` | [Higher field derivatives](response.md#higher-field-derivatives) |
| `observable_names`, `expectation`, `susceptibility`, `susceptibility_tensor` | [Source derivatives](observables.md#source-names-and-combinations) |
| `static_response(per="site")` | [Ground-state energy derivatives, susceptibility and stiffness](response.md#ground-state-derivatives), [selected gap](response.md#susceptibility-and-a-selected-gap-from-inverse-response) |
| `qfi`, `qfi_at`, `quantum_variance` | [Fisher information and the separate quantum variance](frequency-moments.md#quantum-fisher-information) |
| `frequency_moment`, `frequency_moment_at` | [One spectral moment as a thermal series](frequency-moments.md#thermal-series) |
| `frequency_moments`, `frequency_correlation` | [Momentum and real-space frequency moments](frequency-moments.md#what-is-returned) |
| `cumulant` | [Equal-time cumulants](response.md#equal-time-cumulants) |
| `susceptibility_at` | [Connected static response at a specified displacement](response.md#static-susceptibility-at-any-momentum) |
| `static_structure_factor`, `variance`, `covariance`, `covariance_tensor` | [Ordered connected products](response.md#ordered-products) |
| `correlation`, `physical_correlation`, `connected_correlation`, `connected_correlations` | [Cell displacements and site selectors](correlations.md#real-space-pairs) |
| `correlation_length_squared`, `correlation_length` | [Second moments around a chosen momentum](correlations.md#second-moment-length) |
| `hopping`, `band_series`, `branches`, `band_branches`, `spectrum`, `one_particle_weight` | [Dispersion, crossings and intensities](excitations.md) |
| `two_particle`, `pair_weight_series` | [Pair basis and integrated weights](results.md#pair-interaction-and-source-records) |
| `isolated_pair_series` | [Poles and weights within a directly selected family](pairs.md#select-one-family-directly) |
| `pair_bound_series`, `pair_spectrum` | [Pole coefficients](pairs.md#extract-the-formal-pole-series) and [finite-coupling spectrum](pairs.md#resolve-the-continuum) |
| `neutron_intensity`, `neutron_spectrum` | [Integrated](correlations.md#integrated-neutron-weight) and [resolved](sectors.md#resolved-neutron-intensity) scattering |

### One-particle results

Use `r.branches(q, direction=u)` for the formal branches at one momentum.
Read each branch's `energy`, `multiplicity`, `slope` and `curvature`.
For a saved integrated series use `r.one_particle_weight(name, momentum=q)`.
With `point, = r.spectrum([q], at=x)`, iterate `point.levels` for numerical
energies and `level.weight(name)` summed over `level.bands`. Use
`point.total_weight(name)` for the evaluated total and
`point.total_weight_series(name)` for its series. See
[degenerate lines](excitations.md#degenerate-lines-and-neutron-weights).

### Pair results

Each method returns a list of dictionaries, one per momentum in input
order. The classes below live in `glc.pairs`. Each point has a `probes`
tuple of names. Request dynamical probes before running to obtain
weights and intensities. Pass a name from that tuple to a weight or
spectrum method. Weights are per spin and include the whole degenerate group once.

| Method on `r` | Point type | What to read |
|---|---|---|
| [`pair_spectrum(momenta, cutoff=R, at=x)`](pairs.md#resolve-the-continuum) | `PairSpectrum` | `point.levels` contains `PairLevel` groups. Each has a numerical `energy`, `status`, `multiplicity`, `candidates` and, with probes, `weight(name)`. |
| [`pair_spectrum(momenta, solver="green", at=x)`](pairs.md#projected-green-function) | `projected_spectrum` | Check `point["mesh_converged"]` and `point.unresolved`. Read isolated `point.poles`, probe weights and optional `point.spectrum(name)`. Requires NumPy. |
| [`pair_bound_series(momenta)`](pairs.md#extract-the-formal-pole-series) | `PairBoundSeries` | `point.poles` contains `PairPole` multiplets. Read `pole.energy` and `pole.weight(name)` as separate `glc.Series` objects with their own `order`. |
| [`pair_weight_series(momenta)`](pairs.md#what-glc-stores) | `PairWeightSeries` | `point.total_weight(name)` gives a `glc.Series` for the entire retained pair sector. |
| [`isolated_pair_series()`](pairs.md#select-one-family-directly) | `IsolatedPairSeries` | At the saved momenta, `point.poles` gives the individual multiplets and `point.total_weight(name)` gives the selected family's summed series. |

On a spectrum or pole series, `point.bound_states` selects the poles
below the continuum. `point.poles` also includes antibound and in-gap
poles. The series labels refer to small positive coupling.

For a `PairSpectrum`, `point.total_weight(name)` includes every group.
`point.continuum_weight(name)` excludes all isolated poles and
`point.unresolved`. Both work without a frequency grid. To obtain
intensities, pass `frequencies` and `eta` to `pair_spectrum`, then call
`point.spectrum(name)` or `point.spectrum(name, scattering_only=True)`.

See [reading saved pair data](migration.md#reading-saved-pair-data) for
the original tensor records and standalone JSON points.

## Coefficient types

| Type | Operations |
|---|---|
| `glc.Series` | `s(x)` or `s.evaluate(x)`, arithmetic, `truncate`, `derivative`, `integral`, `shifted`, `reciprocal`, `logarithm`, `power`, `compose`, `reversion`. See [known-order rules](accuracy.md#arithmetic-with-a-known-order). |
| `glc.ComplexSeries` | Evaluate at real arguments, truncate or use `real` and `imag` as separate floating series. [Ordered correlations](response.md#ordered-products) can carry phases. |
| `glc.ExactSeries` | Read `coefficients` as fractions, `coefficients_text` as reduced strings and `log_offset` separately. Call `to_numeric()` to fit or evaluate a [rational result](results.md#exact-records). |

All three carry `name`, `variable`, `normalization`, `order` and
`coefficients`. A floating `Series` also provides `coefficients_hex`. Read the full precision of a saved quad series with [`coefficients_decimal`](accuracy.md#quadruple-precision).

```text
glc.ComplexSeries(coefficients, *, variable='x', normalization='', name='')
s.euler(*, at, start, parity=None)
s.euler_table(*, at, start=None, parity=None)
s.wynn(*, at, cycles=1, parity=None)
s.wynn_table(*, at, cycles=None, parity=None)
s.pade(numerator_order, denominator_order)
s.dlog_pade(numerator_order, denominator_order)
s.pade_table(**kwargs)
s.pade_analysis(**kwargs)
s.differential_approximant(p_order, q_order, r_order)
s.ida_table(**kwargs)
```

Euler and Wynn methods on either floating series form the sequence at `at`.
The Padé and differential methods use the module function of the same name with `s`
as the first argument. For example, `s.pade_table(at=1, max_degree=4)`
and `glc.pade_table(s, at=1, max_degree=4)` give the same table.

## Fit objects

| Returned by | Diagnostics and evaluation |
|---|---|
| `pade` or `dlog_pade` | `Pade` exposes `numerator` and `denominator` in ascending order, their `numerator_hex` and `denominator_hex`, `is_dlog`, `origin_power`, `poles`, `zeros`, `near_cancellations` and `reciprocal_condition`. Use `evaluate(x)`, [`pole_diagnostics()` or `select_pole()`](extrapolation.md#when-two-positive-poles-survive). |
| `differential_approximant` | `DifferentialApproximant` holds `p`, `q`, `r`, `initial`, `singularities` and `reciprocal_condition`. Call [`evaluate(x, relative_tolerance=1e-10, absolute_tolerance=1e-12)`](extrapolation.md#integrated-differential-approximants). |
| `entropy_pade` | `EntropyContinuation` records `ground_energy`, `infinite_temperature_energy`, `infinite_temperature_entropy`, `alpha`, `entropy_power`, `energy_power`, `regularizer`, `regularizer_coefficients` and `regularizer_coefficients_hex`. See [`evaluate_energy(e)` and `low_temperature_amplitude()`](accuracy.md#compare-at-fixed-temperature). |

In a [Padé table](extrapolation.md#screen-a-table-before-quoting-a-value)
read `status` first. A rejected row carries `reason`. A successful fit
can have a finite `value` at the requested `at` and still have
`eligible=False`. Check `pole_between_origin_and_evaluation`. A
[consensus across fits](extrapolation.md#compare-degrees-and-orders)
is a separate diagnostic.

## Keyword index

This index groups keyword-only arguments by the choice they control.
It includes positional arguments where the same name is often used
as a keyword. Follow the linked entries for defaults, restrictions
and worked examples. Pass [memory and count limits](performance.md#diagnose-a-stopped-calculation)
and [NLCE options](nlce.md#limits-and-solver-options) inside `limits`,
for example `limits={"max_clusters": 100_000}`.

### Model and geometry

| Keywords | Meaning |
|---|---|
| `dimension`, `coordinates`, `label` | [Periodic axes, position convention and species](hamiltonians.md#the-cell-fixes-the-translation-convention). The default position convention is Cartesian. |
| `shell`, `tolerance`, `symmetry_tolerance` | [Neighbor shells](hamiltonians.md#choose-bonds-by-displacement-or-distance) start at one. Distance grouping and spatial discovery use separate tolerances. |
| `spin`, `sites`, `name` | [Populate a cell](hamiltonians.md#spins-fields-and-anisotropy) using spins or a complete site specification. The model name labels the result. |
| `field`, `g`, `mu_b`, `onsite` | [Physical Zeeman coupling and onsite matrix](hamiltonians.md#check-the-field-convention-before-a-longer-run) or [spin polynomial](hamiltonians.md#build-onsite-spin-polynomials). A local field overrides the uniform field. |
| `rank`, `q` | [Tensor indices](hamiltonians.md#construct-higher-rank-onsite-operators) for `spin_tensor`. Here `q` is a component index. |
| `h0`, `v`, `offsets`, `physical_spins` | [Local matrices](hamiltonians.md#finite-matrix-spaces), weak term, operator positions and an optional count for per-spin normalization. |
| `j`, `coefficient`, `part` | [Exchange or product strength](#interaction-overloads) and internal block assignment `"h0"` or `"v"`. |
| `lattice`, `observable`, `observables`, `static_response`, `static_structure` | [Explicit request fields](migration.md#translating-individual-calls) on the direct builders. |

### Numerical linked-cluster expansions

| Keywords | Meaning |
|---|---|
| `temperatures`, `betas`, `ground_state` | Choose [positive temperatures or inverse temperatures](nlce.md#a-first-calculation), or the [unique ground state](nlce.md#zero-temperature) of every cluster. |
| `dense_solver` | [Thermal NLCE eigensolvers](nlce.md#optional-onemkl-eigensolvers) with `"auto"`, `"cpu"`, `"eigen"`, `"mkl"` or [`"cuda"`](nlce.md#optional-cuda-eigensolvers-and-measurements). |
| `solver` | [Pair spectra](pairs.md#resolve-the-continuum) support `"box"` (default) and `"green"`. [Ground-state selection](nlce.md#optional-xdiag-solver) uses `"auto"`, `"ed"` or `"xdiag"`. [Quenches](nlce-states.md#matrix-free-propagation) support `"ed"` and `"krylov"`. |
| `nlce_kubo_sum`, `nlce_time_sum` | Inside `limits`, select how to sum [static susceptibilities](nlce.md#summing-static-responses-across-temperatures) or [time traces](nlce.md#summing-a-time-grid). Both default to `"auto"`. |
| `expansion`, `ordering` | Specify [which clusters enter each order](nlce.md#choose-what-grows). The default is `glc.sites()`. |
| `bonds`, `links`, `remaining` | Select the [network or template](nlce.md#triangles-tetrahedra-and-custom-groups) and how to treat uncovered bonds. |

### Reference, measurement and execution

| Keywords | Meaning |
|---|---|
| `algorithm`, `backend`, `arithmetic` | [Expansion and arithmetic choices](references.md#algorithm-and-arithmetic-choices). Use `"abstract_graphs"` for [graph reuse](abstract-graphs.md). The thermal backend selects spin or general local calculations. |
| `axis`, `normal`, `embedding` | [Local classical spin spaces](classical.md#choose-a-spin-space) in the physical coordinates of the model. |
| `axis`, `wrap`, `tol` | [Cylinder translations and transverse momentum tolerance](hamiltonians.md#infinite-cylinders). |
| `orders` | [Cumulant orders to compute](response.md#equal-time-cumulants). |
| `reference_branch` | [Explicit continuation of a specified Ising phase](references.md#ising-axes-and-a-longitudinal-shift). |
| `gap` | [Include a selected gap in the inverse response](response.md#susceptibility-and-a-selected-gap-from-inverse-response). |
| `axes`, `auxiliary_field` | [Ising axes and optional signed longitudinal shift](references.md#ising-axes-and-a-longitudinal-shift). |
| `field_order` | [Highest field derivative](response.md#higher-field-derivatives) in a thermal calculation. The default is two. |
| `reference_fields` | [Independent vector fields](references.md#physical-and-independent-fields) in energy units in the high-field reference. |
| `internal_symmetry`, `internal` | [Verify charges, total spin or joint generators](sectors.md#when-a-symmetry-protects-a-pair) in a local-product calculation or inspect the available actions. |
| `reference_exchanges` | [Split the exchange on one bond](references.md#split-the-exchange-on-one-bond) between the block reference and its perturbation. |
| `blocks`, `strong`, `block_origins` | [Periodic partition](references.md#dimers-across-a-cell-boundary), internal exchanges in the reference and origins in cell coordinates. |
| `order` | Highest requested power in a series or the [cluster size measure](nlce.md#choose-what-grows) in NLCE. Check individual known orders after derivatives. You can select a smaller [analysis order](excitations.md#formal-series-or-evaluated-energies). |
| `symmetry` | Enable reduction or [choose an action](performance.md#check-the-symmetry-action) on the constructor. The `glc.run` override takes a Boolean. |
| `limits` | [Workspace budgets and count caps](performance.md#diagnose-a-stopped-calculation). Inside this mapping, `max_clusters` is an optional count cap. Omit it or use `None` for memory limits alone. |
| `wave_storage` | [Local wave storage](performance.md#local-state-spaces-and-wave-storage). |
| `threads`, `progress` | [Requested workers and callback](performance.md#establish-a-control-calculation) on `run`. |
| `site`, `weights`, `prefix`, `direction` | [Select one spin or give all spin weights](observables.md#spin-and-magnetic-moment). Use a Cartesian axis or a vector. A spin projection retains its magnitude. |
| `tensor`, `tensors` | [One shared or several ordered bond tensors](observables.md#bond-order-and-exchange-energy). Supply exactly one form. |
| `kind`, `contact`, `a_power`, `b_power`, `wavevector` | [Energy derivatives](response.md#ground-state-derivatives), quadratic insertion, powers of the expansion parameter and modulation of the linear insertion. |
| `method` | Select `"auto"`, `"direct"` or `"inverse_moment"` for a [static response](response.md#ground-state-derivatives). |
| `levels`, `particle_grading` | [Excited levels](sectors.md#choose-the-local-states) or [local number assignments](sectors.md#how-spin-grading-works). A grading changes the physical sector. |
| `bare_energy` | [Unperturbed excitation energy](pairs.md#select-one-family-directly) selecting an isolated pair family. |
| `momenta`, `evaluate_at`, `pairs` | [Initial spectral evaluation](excitations.md#a-magnon-on-a-polarized-chain) or [static momenta and real-space pair selection](correlations.md#preselecting-pairs). |

### Results and extrapolation

| Keywords | Meaning |
|---|---|
| `delta` | [Translation of the second probe](ground-moments.md#calling-conventions) in unit cells. |
| `planes`, `indices`, `plan_only` | [Perturbative Rényi series](renyi.md#calling-conventions) or [numerical ground-state entanglement](nlce-states.md#ground-state-cuts) including the von Neumann entropy and optional planning. |
| `times` | Sample [equilibrium correlations](nlce.md#equilibrium-time-correlations) at one temperature or follow [a quench](nlce-states.md#quench-from-a-product-state). |
| `initial`, `krylov_dimension`, `max_steps`, `tolerance` | [Quench preparation and propagation](nlce-states.md#quench-from-a-product-state). |
| `energy_tolerance` | [Diagonal ensemble](nlce-states.md#diagonal-ensemble) resolution in energy units. |
| `powers` | [Experimental zero-temperature frequency powers](ground-moments.md#calling-conventions) independent of the expansion order. |
| `per`, `connected` | [Physical spin or cell normalization](observables.md#normalization-and-known-order) and [subtraction of disconnected products](correlations.md#real-space-pairs). |
| `spatial` | Save the [static thermal susceptibility by displacement](response.md#static-susceptibility-at-any-momentum) for later Fourier queries. |
| `momentum`, `momenta`, `at` | One reciprocal coordinate vector or a list of them. `at` is the [evaluation point](excitations.md#formal-series-or-evaluated-energies) in the series variable. |
| `direction` | [Band derivative](excitations.md#slopes-curvatures-and-crossings) in reciprocal cell coordinates, [second moment](correlations.md#second-moment-length) in Cartesian space, or [neutron projection](correlations.md#integrated-neutron-weight) at zero wavevector. |
| `components`, `form_factor`, `sector` | [Neutron channels, form factor and spectral sector](correlations.md#integrated-neutron-weight). |
| `probes` | [Recombine saved transition amplitudes](excitations.md#dynamical-structure-factor) or provide native probes in a [direct request](migration.md#translating-individual-calls). |
| `cutoff`, `fixed_cutoff`, `mesh`, `max_dimension`, `tolerance` | [Relative-coordinate radius, growth, continuum sampling, matrix size and pole checks](pairs.md#when-a-small-radius-misses-the-pole). The open-box spectrum requires an explicit radius. |
| `mesh`, `max_mesh`, `tolerance`, `find_poles`, `max_workspace_bytes` | [Projected pair solver](pairs.md#projected-green-function) grid refinement, convergence, optional pole search and numerical workspace estimate. |
| `relative_parity`, `relative_axis`, `flavor_exchange` | [Symmetry channel](sectors.md#resolve-a-symmetry-channel) of the formal pair solve. |
| `frequencies`, `eta` | [Frequency grid and broadening](pairs.md#from-levels-to-a-structure-factor) in energy units. |
| `scattering_only` | On `PairSpectrum.spectrum`, broaden only the [continuum groups](pairs.md#from-levels-to-a-structure-factor). |
| `name`, `normalization`, `variable` | [Series labels](accuracy.md#arithmetic-with-a-known-order). Changing a label does not rescale a coefficient. |
| `partial_sums`, `increments`, `cycles`, `start`, `parity` | [Euler and Wynn](extrapolation.md#euler-and-wynn-transformations) input sequence, depth, first tail order and optional even or odd orders. |
| `dlog`, `max_degree`, `min_order` | [Target function, degree cap and lowest input order](extrapolation.md#compare-degrees-and-orders). |
| `positive`, `interval`, `residue_sign`, `exclude_defective` | [Physical filters and candidate exclusions](extrapolation.md#when-two-positive-poles-survive). The appropriate residue sign depends on the observable. |
| `x_scale`, `f_scale`, `real_tolerance`, `cancellation_tolerance`, `residue_tolerance` | [Pole diagnostics](extrapolation.md#near-cancellation) for real-axis tests, close zeros and small residues. |
| `min_fits`, `min_orders`, `match_tolerance` | [Pole agreement](extrapolation.md#compare-degrees-and-orders) across approximants and input orders. |
| `relative_tolerance`, `absolute_tolerance` | [Numerical integration accuracy](extrapolation.md#integrated-differential-approximants) for a differential fit. |
| `ground_energy`, `alpha`, `regularization` | [Independent low-temperature information and regularization](accuracy.md#entropy-continuation) for entropy continuation. |

Return to the [Python guide](../python-interface.md).
