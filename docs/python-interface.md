# GLC Python guide

GLC calculates perturbative series and [numerical cluster sums](python/nlce.md). Define
the Hamiltonian once, choose an expansion and request the measurements
you need. The Python package runs the native solver in the same process.

**[Install and run the first example](python/getting-started.md)** ·
[API index](python/api.md) · [Keyword index](python/api.md#keyword-index) ·
[Example scripts](../examples/python/README.md) · [Command line](python/migration.md#run-a-calculation-from-the-command-line)

## Tutorials by topic

| Getting started | What you can do |
|---|---|
| [1. First calculations](python/getting-started.md) | Install GLC, check the Curie term of a square antiferromagnet and calculate the triplet dispersion of a dimerized chain. |
| [2. Building Hamiltonians](python/hamiltonians.md) | Set up a unit cell, assign exchange tensors, specify local fields, combine spin and matrix sites and [wrap a layer into a cylinder](python/hamiltonians.md#infinite-cylinders). |
| [Choosing a reference](python/references.md) | Compare three expansions of one chain, translate a dimer across the cell boundary and select an algorithm. |
| [3. Choosing and measuring observables](python/observables.md) | Look up a request and its result, check which expansions support it and choose a normalization. |

| Thermodynamics and correlations | What you can do |
|---|---|
| [Classical spins](python/classical.md) | Compute thermodynamics, response and equal-time correlations of unit spins with mixed local dimensions. |
| [Response functions](python/response.md) | Compare susceptibility with fluctuations, compute [higher field derivatives](python/response.md#higher-field-derivatives) and calculate ground-state energy derivatives. |
| [Equal-time correlations](python/correlations.md) | Extract real-space pairs and correlation lengths, then compare equal-time neutron weight with the one- and two-particle contributions. |
| [Frequency moments](python/frequency-moments.md) | Expand spectral moments in inverse temperature or compute their infinite-temperature values directly. |
| [Quantum Fisher information](python/thermal-qfi.md) | Estimate the entanglement depth of the Heisenberg chain and compare with neutron data for KCuF₃. |
| [Strong coupling at fixed temperature](python/strong-coupling.md) | Expand in weak interactions between finite blocks at a fixed temperature with the experimental solver. |

| Numerical cluster sums | What you can do |
|---|---|
| [Numerical linked-cluster expansions](python/nlce.md) | Choose a cluster family, estimate the cost and read partial sums at each temperature or in the ground state. |
| [Equilibrium time correlations](python/nlce.md#equilibrium-time-correlations) | Calculate ordered complex correlations at zero momentum for one temperature, including infinite temperature. |
| [Quenches and entanglement](python/nlce-states.md) | Evolve a product state, calculate its diagonal ensemble or measure ground-state entropy and thermal logarithmic negativity. |

| Excitations and entanglement | What you can do |
|---|---|
| [4. Excitations and scattering](python/excitations.md) | Calculate band series, handle crossings and recombine dynamical probes along a new path. |
| [Bound states and continua](python/pairs.md) | Compare two routes to the same pair pole and check a broadened spectrum against the infinite-chain solution. |
| [Particle sectors](python/sectors.md) | Select local multiplets, check higher-spin grading and resolve two-triplet channels on a dimerized chain. |
| [Coupled one- and two-particle spectra](python/experimental.md) | Follow a mode as it mixes with a continuum using the experimental coupled Hamiltonian. |
| [Kitaev magnet in a field](python/coupled-kitaev.md) | Track the spectral weight of a honeycomb magnet as the field changes. |
| [Ground-state frequency moments](python/ground-moments.md) | Choose the frequency powers independently of the Hamiltonian order in the experimental moments calculation. |
| [Rényi series](python/renyi.md) | Expand ground-state entanglement or thermal mutual information across a cut with the experimental solvers. |

| Accuracy and performance | What you can do |
|---|---|
| [5. Accuracy and computational cost](python/accuracy.md) | Check rational coefficients, propagate known orders and continue the entropy of an XX chain. |
| [Extrapolation and singularities](python/extrapolation.md) | Compare Padé and integrated differential approximants, inspect Dlog residues and diagnose ambiguous poles. |
| [Planning a run](python/performance.md) | Check symmetry against a control, measure growth through ninth order and diagnose workspace failures. |
| [Abstract graphs](python/abstract-graphs.md) | Reuse the same cluster calculation across lattice embeddings and inspect the trace algorithm. |

| Python reference | What you can do |
|---|---|
| [6. Python API reference](python/api.md) | Look up a public name, object method or keyword. |
| [Reading and reusing results](python/results.md) | Decode saved series, site maps, spectral tensors, pole weights and exact coefficients. |
| [Requests and native input](python/migration.md) | Edit an input, translate block and probe definitions and export native JSON. |
| [Command line](python/migration.md#run-a-calculation-from-the-command-line) | Build the executable, run a square magnet and fit the saved heat capacity. |

## Find a measurement or analyze a result

| Goal | Guide |
|---|---|
| Choose between thermal calculations | [Taylor coefficients in inverse temperature](python/references.md#high-temperature-expansion) or [numerical sums on a temperature grid](python/nlce.md#a-first-calculation) |
| Plan a numerical cluster sum | [What order counts](python/nlce.md#choose-what-grows), [memory and solver settings](python/nlce.md#limits-and-solver-options), [temperature sweeps](python/nlce.md#summing-static-responses-across-temperatures), [time grids](python/nlce.md#summing-a-time-grid) |
| Measure thermodynamic quantities | [Normalization and known order](python/observables.md#normalization-and-known-order), [spin and moment](python/observables.md#spin-and-magnetic-moment), [thermal susceptibility](python/response.md#one-spin-in-a-field), [bond order](python/observables.md#bond-order-and-exchange-energy) |
| Measure the ground state | [Ordered moment](python/observables.md#ordered-moment-in-an-ising-expansion), [general local operators](python/observables.md#operators-on-general-local-spaces), [energy derivatives](python/response.md#ground-state-derivatives) |
| Calculate equal-time correlations | [Ordered covariances](python/response.md#ordered-products), [real space](python/correlations.md#real-space-pairs), [correlation lengths](python/correlations.md#second-moment-length), [integrated neutron weight](python/correlations.md#integrated-neutron-weight) |
| Compute spectra and intensities | [Dispersion series](python/excitations.md#formal-series-or-evaluated-energies), [dynamical structure factor](python/excitations.md#dynamical-structure-factor), [pair spectra](python/pairs.md#which-calculation-do-i-need), [pair result types](python/api.md#pair-results), [neutron scattering](python/correlations.md#integrated-neutron-weight) |
| Work with a saved result | [Inspect orders and save](python/results.md), [change momenta after reload](python/getting-started.md#save-once-and-change-the-momentum), [combine operators](#combining-saved-operators) |
| Assess accuracy or cost | [Quadruple precision](python/accuracy.md#quadruple-precision), [Rational arithmetic](python/accuracy.md#check-the-coefficients-exactly), [entropy continuation](python/accuracy.md#entropy-continuation), [extrapolation](python/extrapolation.md), [symmetries](python/performance.md#check-the-symmetry-action), [timing estimates](python/performance.md#estimate-one-more-order), [workspace limits](#state-and-workspace-limits) |

## Build a Hamiltonian and choose an expansion

The [alternating chain](python/getting-started.md#one-alternating-chain-two-expansions)
shows how to use one physical model for a thermal trace and a
zero-temperature dimer expansion. The following notes link to
the corresponding calculations and reference entries.

### Cell and exchange conventions

Use primitive vectors as rows and Cartesian positions by default.
Bond shifts are integer cell translations. For a reversed link,
transpose the exchange tensor. See [geometry](python/hamiltonians.md#the-cell-fixes-the-translation-convention)
and [interaction overloads](python/api.md#interaction-overloads).

### Bond observables

Use `bond_energy` to include the couplings or `bond_operator` for
independent tensors. An ordered `tensors=` list can assign a different
operator to every link. See [bond order](python/observables.md#bond-order-and-exchange-energy).

### Reference systems and measurements

Compare the [four standard series expansions](python/references.md#which-constructor-fits-the-model)
with the [measurement support table](python/observables.md#which-expansions-support-it).
Each calculation takes a snapshot of its model. Inspect `calc.describe()`
before running.

### Auxiliary longitudinal Ising field

A [longitudinal shift](python/references.md#ising-axes-and-a-longitudinal-shift)
keeps the diagonal exchange in the reference. A signed strength in
energy units applies along each existing axis. Use a scalar, a sequence
in basis order or a complete site mapping. The shift cancels at $\lambda=1$.

For ordinary runs a nonzero shift supports floating Ising `sites` energy, one
[onsite or bond expectation](python/observables.md#transverse-observables-with-an-auxiliary-field)
and default one-particle excitations. With a shift, `site_level_bound`
supports energy alone or one [diagonal expectation](python/observables.md#diagonal-expectations-at-large-spin).
Off-diagonal observables use the full product
basis on the retained clusters. Explicit level lists, static and dynamical
responses, pairs, other algorithms and rational arithmetic are rejected.
All-zero strengths preserve the ordinary defaults. Inspect
`r["auxiliary_field"]`, `r["decomposition"]` and
`r["physical_lambda"]` for an active shift.

[Experimental coupled spectra](python/experimental.md#ising-references-and-auxiliary-fields)
also accept an auxiliary field. This separate route uses interaction
clusters to compute the joint one- and two-particle Hamiltonian and
dynamical probe amplitudes.

### Independent reference fields

`glc.high_field` can start from [independent vector fields](python/references.md#physical-and-independent-fields).
Supply one nonzero vector per site in energy units. Physical fields
and magnetic tensors still enter the physical Hamiltonian. The
[honeycomb example](../examples/python/reference_fields.py) includes pair intensities.

Energy alone with independent fields uses the [induced-site expansion](python/references.md#physical-and-independent-fields)
by default. For a control use `algorithm="clusters"` or disable the
local-level reduction with `limits={"site_level_bound": False}`. High
field with physical onsite references, observables, responses or
excitations requires interaction clusters.

### Matrix and mixed sites

Use [named operators](python/hamiltonians.md#finite-matrix-spaces) for
finite local systems. A [mixed cell](python/hamiltonians.md#mix-a-spin-with-a-three-level-site)
can also contain physical spins. Use per-cell quantities if a local
space has no physical spin count.

## Physical spin in Python

Write `spin=0.5`, `spin=1` or `spin=Fraction(3, 2)`. Use the keyword
`spin=` on `spin_tensor`. The [input guide](python/migration.md#physical-spin-and-tensor-conventions)
explains doubled spins in native files.

Spins must be positive multiples of $1/2$ with $2S+1$ representable
as a native index. Full spin matrices require $S\leq50$. Larger spins
can use [certified compact site calculations](python/observables.md#diagonal-expectations-at-large-spin)
for qualifying Ising and independent-field energies and explicitly
bounded Ising hopping. If certification fails above that range,
the solver stops before allocating full matrices.

### Saving an input for the CLI

Use `glc.native_input(calc.request())` to [export a JSON-ready input](python/migration.md#edit-and-export-an-input).
Use `r.save(path)` for a completed calculation.

## Calculate and preserve a series

[Read a result](python/results.md) with `glc.Result.load(path)`.
Keep the accompanying `.sites.json` for grouped physical sites. Read
`s.order` on each series. Thermal source derivatives lose a power
relative to the requested expansion order.

### State and workspace limits

By default, GLC limits the memory used to store clusters. There is no
fixed cluster count. Set `limits={"max_clusters": 100_000}` for an
explicit cap or `limits={"max_support_workspace_bytes": 2 << 30}` for
a 2 GiB support budget. If you set both, both apply.

`max_states` separately limits the basis size of a finite problem.
Even without a state cap, the basis must fit the available workspace
and the solver's integer indices. See [diagnosing a stopped calculation](python/performance.md#diagnose-a-stopped-calculation)
and [how workspace estimates work](python/performance.md#how-workspace-estimates-work).

## Spin and magnetic moment observables

Use `glc.spin("z")` for a Cartesian component or `glc.spin(d)` for a
projection along a vector of any length. `glc.moment(d)`
includes the local magnetic tensor and $\mu_B$. See the
[field derivative check](python/observables.md#spin-and-magnetic-moment).

## Thermal response matrix

The [anisotropic chain](python/migration.md#thermal-response-matrix)
combines three physical moments and a staggered spin. Pass a list
of names to `susceptibility_tensor` to select a submatrix.

## Thermal variances and ordered covariances

A susceptibility is a source derivative. For the connected equal-time
product $\langle A^\dagger B\rangle_c$ use [ordered covariances](python/response.md#ordered-products).
[Save the measurements](python/response.md#when-does-a-query-start-a-calculation)
before loading the result in another session.

## Combining saved operators

| Saved data | Allowed combination |
|---|---|
| [Named sources](python/observables.md#source-names-and-combinations) | Real sums of whole sources. Both arguments enter the susceptibility. Use exact weights for rational results. |
| [Equal-time probes](python/response.md#ordered-products) | Complex coefficients with conjugation on the first argument. Use `(name, site)` to select a spin or moment within a channel. |
| [Dynamical probes](python/excitations.md#dynamical-structure-factor) | Supply `probes=` with new combinations of saved amplitudes. Their phases matter for interference. |

## Real-space correlations

[Select a pair and a translation](python/correlations.md#real-space-pairs)
with original sites or compiled components. Only the connected part
vanishes outside the computed support. Use the Fourier queries to retain
[basis offsets](python/correlations.md#basis-phases).

## Second-moment correlation length

[Calculate the squared length](python/correlations.md#second-moment-length)
as a series near a peak. Evaluate before taking the square root.

## Magnetic neutron weights

Compare the [integrated equal-time weight](python/correlations.md#integrated-neutron-weight)
with [one-particle lines](python/excitations.md#degenerate-lines-and-neutron-weights)
and a [resolved pair spectrum](python/sectors.md#resolved-neutron-intensity).

## Local systems

For [local-product resonance checks](python/sectors.md#when-a-symmetry-protects-a-pair) GLC
automatically tries commuting charges and, on eligible isotropic
blocks, total spin. See the [four-spin tube](python/sectors.md#when-a-symmetry-protects-a-pair)
and [singlet plaquette](python/sectors.md#distinguishing-two-singlets-from-a-triplet) examples.

Group physical spins into [translated dimers](python/references.md#dimers-across-a-cell-boundary)
or [reusable blocks](python/references.md#a-reusable-block-template).
[Local selection rules](python/performance.md#check-the-symmetry-action)
act independently of lattice symmetry. Compare with
`limits={"selection_rules": False}` to turn off the associated pruning.

## Build a general model

Start with [`glc.model`](python/api.md#hamiltonians) for a new system.
For an existing `glc.Model` or `glc.Block` calculation, follow the
[side-by-side dimer comparison](python/migration.md#from-block-requests-to-physical-sites).

## Extrapolate and inspect failures

The [XX chain](python/extrapolation.md#screen-a-table-before-quoting-a-value)
shows why a finite fitted value can be unusable even for exact input coefficients.

### Selecting poles and comparing orders

Check [nearby zeros](python/extrapolation.md#near-cancellation) and
[agreement between degrees and orders](python/extrapolation.md#compare-degrees-and-orders).
Several stable candidates can remain.

### Pole residues and differential approximant tables

Check [Dlog residue signs](python/extrapolation.md#leading-powers-and-residues)
and compare with [integrated differential approximants](python/extrapolation.md#integrated-differential-approximants).

## Reuse hopping and response amplitudes

A [saved result](python/results.md#hopping-and-dynamical-tensors)
supports new momentum paths. Distinguish [formal branch coefficients
from evaluated energies](python/excitations.md#formal-series-or-evaluated-energies).

### Real-space hopping

A [hopping key](python/excitations.md#reading-a-hopping-coefficient)
contains the row flavor, column flavor and column cell minus row cell.

## Mixed-spin pair spectra

Inspect [local grading](python/sectors.md#how-spin-grading-works) and
the [pair basis](python/results.md#pair-interaction-and-source-records).
A high-field spin of at least one can host a normalized local double.
The [higher-spin example](../examples/python/higher_spin_pairs.py)
uses a local probe of this transition.

## Runnable examples and validation

Use the [example catalogue](../examples/python/README.md) for short
scripts. The [tests](../tests/) check coefficients, API signatures and
saved results.

### CLI coverage in Python

The [command lookup](python/migration.md#cli-coverage-in-python) maps CLI
commands to Python methods for running expansions, analyzing spectra
and fitting series.

## Entropy continuation

The [worked entropy calculation](python/accuracy.md#entropy-continuation)
requires a ground energy and a low-temperature exponent. It checks the
predicted heat capacity and the asymptotic amplitude independently.
