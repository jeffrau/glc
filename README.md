# General Linked Cluster (GLC)

[Website](https://jeffrau.ca/glc/) · [Tutorials](https://jeffrau.ca/glc/tutorials.html) · [Verification](https://jeffrau.ca/glc/verification.html)

> **Generative AI wrote the code for GLC and carried out the [comparisons with published results](https://jeffrau.ca/glc/verification.html).** I directed the development and verification process. Based on this extensive testing, I believe GLC is correct, although I do not understand its internal workings well enough to independently assess the implementation. As with any scientific software, please verify the results you rely on in your research.

GLC is a C++20 library with a Python interface for linked-cluster expansions
of quantum and classical magnets. It computes thermodynamics
and equal-time correlations directly in the thermodynamic limit. For quantum
models it also computes ground-state properties, excitation energies and
spectral weights.

Perturbative calculations return Taylor coefficients. For quantum magnets,
[numerical linked-cluster expansions](docs/python/nlce.md) (NLCE) return
observables at specified temperatures or in the ground state. Both methods
subtract the contributions of each cluster’s subclusters and sum the resulting
weights over lattice embeddings. You can save the results and compare
extrapolations without repeating the calculation.

[Installation](#installation) · [Python](#python) · [C++](#c-library) · [Command line](#command-line) · [Benchmarks](#benchmarks)

## Models

GLC supports one, two or three periodic directions and an arbitrary finite
basis. The spin Hamiltonian is

$$
H = \sum_{(i,j)} \mathbf S_i^{\mathsf T} J_{ij}\mathbf S_j
  + \sum_i \left(A_i-\mu_B\,\mathbf B_i^{\mathsf T}g_i\mathbf S_i\right).
$$

Each bond appears once. The real $3\times3$ exchange matrix can differ on
every bond and need not be symmetric. Sites can have different integer or
half-integer spins, Hermitian onsite terms $A_i$, fields and $g$ tensors.
Interactions must have finite range.

A site can also represent a [finite quantum system](docs/python/hamiltonians.md#finite-matrix-spaces).
You can group physical spins into dimers, trimers or plaquettes, or supply
local matrices and couple them through products of named operators. This
allows the same calculation to describe a lattice of coupled singlets or a
model with no underlying spin representation.

[Classical thermal calculations](docs/python/classical.md) use unit spins.
A site can carry an Ising sign along a local axis, a vector in a local plane,
a Heisenberg spin or a unit vector with any positive number of components.
Different sites may use different subspaces of a common spin space. Onsite
anisotropies are polynomials in the physical spin components.
By default, classical thermodynamics and uniform responses use vertex
renormalization. Spatial correlations use ordinary clusters. You can
[select either algorithm explicitly](docs/python/classical.md#choosing-a-classical-solver).

## Choosing an expansion

The high-temperature series uses $\beta=1/(k_B T)$. For a zero-temperature
series GLC expands in $\lambda$ about a reference Hamiltonian $H_0$,

$$
H(\lambda)=H_0+\lambda(H-H_0).
$$

The physical Hamiltonian is recovered at $\lambda=1$. NLCE solves the
physical Hamiltonian on open clusters directly. Its order measures cluster
size according to the [chosen scheme](docs/python/nlce.md#choose-what-grows).

| Python constructor | Expansion |
|---|---|
| `glc.high_temperature` | At infinite temperature, all states have equal weight. Expand the Boltzmann operator $e^{-\beta H}$ about $\beta=0$ using the full Hamiltonian. |
| [`glc.nlce`](docs/python/nlce.md) | Sum finite quantum clusters at the requested temperatures or use `ground_state=True` for zero temperature. |
| `glc.ising` | Choose a spin axis at each site. Take the diagonal part of $H$ in that basis as $H_0$ and expand in the off-diagonal terms. |
| `glc.high_field` | Start from independent spins. Use the physical onsite terms or a set of reference fields for $H_0$ and treat exchange perturbatively. |
| `glc.local_product` | Start from the product of the unique ground states of isolated dimers, plaquettes or other units. Expand in the couplings between them. |

For [strong coupling at fixed temperature](docs/python/strong-coupling.md),
`glc.experimental.strong_coupling` keeps the full thermal spectrum of each
block and expands in the interactions between blocks.

### Observables

The [Python measurement guide](docs/python/observables.md#find-a-measurement)
matches each quantity to its calculation request and result accessor.
The [excitation and scattering tutorial](docs/python/excitations.md)
follows a magnon across a band crossing and separates a
[bound state from the scattering continuum](docs/python/pairs.md).

- **Thermodynamics.** Compute $\log Z$, energy, entropy, heat capacity,
  expectation values and the static susceptibility matrix. GLC evaluates
  [equal-time covariances](docs/python/response.md#ordered-products)
  directly. For a probe $Q$ that does not commute with $H$, the static
  susceptibility generally differs from $\beta\,\mathrm{Var}(Q)$.
- **[Frequency moments](docs/python/frequency-moments.md).** Compute real-space and
  momentum-resolved spectral moments as high-temperature series or directly at infinite temperature
  for spin, matrix and composite sites using nested commutators.
  The experimental [zero-temperature calculation](docs/python/ground-moments.md)
  returns a series in the Hamiltonian parameter for each requested power
  of frequency, summed over the entire excited spectrum.
- **Ground states.** Calculate the energy, uniform or staggered magnetization,
  bond order, static response and [equal-time correlations](docs/python/correlations.md)
  in real or momentum space.
- **Excitations.** Compute real-space hopping amplitudes, dispersion relations
  and [one-particle contributions to the dynamical structure factor](docs/python/excitations.md#dynamical-structure-factor).
  The [two-particle expansion](docs/python/pairs.md) gives the irreducible
  interaction, bound-state energies and weights, and scattering continua.
- **[Thermal entanglement](docs/python/nlce-states.md#thermal-logarithmic-negativity).**
  Measure logarithmic negativity across a cut with `glc.log_negativity` or
  expand [quantum Fisher information](docs/python/thermal-qfi.md) for a named spin probe.
- **[Ground-state entanglement](docs/python/nlce-states.md#ground-state-cuts).**
  Use `glc.renyi_entropy` to compute interface, edge and corner contributions
  with NLCE. Positive indices include one for von Neumann entropy.
  The experimental [perturbative series](docs/python/renyi.md) requires
  integer indices starting at two.
- **[Equilibrium time correlations](docs/python/nlce.md#equilibrium-time-correlations).**
  Calculate ordered, connected thermal NLCE traces at zero momentum
  for selected pairs of operators at one temperature.
- **[Quenches and diagonal ensembles](docs/python/nlce-states.md).**
  Evolve a product state using dense ED or matrix-free Krylov propagation.
  Compute infinite-time averages using full energy eigenspaces.
- **Experimental coupled spectra.** [`glc.experimental.coupled`](docs/python/experimental.md)
  expands one- and two-particle states together, including conversion between
  them. Use it to study how spectral weight moves between a mode and a
  continuum. Check the series order and relative-coordinate cutoff separately.
- **Series analysis.** [Check truncation and extrapolation errors](docs/python/accuracy.md),
  [compare Padé and Dlog-Padé
  poles and residues across orders](docs/python/extrapolation.md), fit integrated
  differential approximants, or use
  [entropy continuation](docs/python/accuracy.md#entropy-continuation) with known low-temperature information.

## Installation

Install the [system prerequisites](docs/python/getting-started.md#install-the-prerequisites)
and run the following commands from the repository root. The installer
creates or reuses `.venv` and checks that Python can load GLC.

```sh
./install
. .venv/bin/activate
```

For [quadruple precision](docs/python/accuracy.md#quadruple-precision)
and [exact rational arithmetic](docs/python/accuracy.md#check-the-coefficients-exactly)
in one build, use `./install --full` in place of `./install`. You can also
use `./install --quad` or `./install --gmp` separately. Quad requires a
C++23 toolchain with `std::float128_t` support. GMP needs its C++ bindings.

The standard build requires a C++20 compiler, CMake 3.20 or newer, Eigen,
Boost headers and nlohmann/json. Python users need Python 3.10 or newer.
To install directly into an existing Python environment, run
`python -m pip install .` from the repository root.

OpenMP enables parallel cluster calculations. With spglib, GLC can infer
[spatial and spin symmetries](docs/python/performance.md#check-the-symmetry-action) and check them against
the Hamiltonian and reference state. Both dependencies are optional.

## Python

Start with [installation and first calculations](docs/python/getting-started.md).
For other lattices, spin sizes or local matrix spaces see
[building Hamiltonians](docs/python/hamiltonians.md) and
[choosing a reference](docs/python/references.md).

### Square-lattice Heisenberg antiferromagnet

For spin $1/2$ and nearest-neighbour exchange $J=1$, compute the heat
capacity and uniform spin susceptibility per spin.

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

calc = glc.high_temperature(model, order=4)
calc.add_observable("mz", glc.spin("z"))
result = calc.run()

cv = result.heat_capacity()
chi = result.susceptibility("mz")
print(cv.coefficients)   # (0.0, 0.0, 0.375, 0.1875, -0.1640625)
print(chi.coefficients)  # (0.0, 0.25, -0.25, 0.125)
```

Entry $n$ multiplies $\beta^n$. At order four, $\log Z$, heat capacity and
entropy are known through $\beta^4$. Differentiation leaves the energy and
susceptibility known through $\beta^3$. The heat capacity per spin in units
of $k_B$ starts at $3\beta^2/8$, and the Curie term in $\chi$ is $\beta/4$.

### Classical square-lattice ferromagnet

For unit vectors in the $xy$ plane, the Curie constant per spin is
$\langle S_x^2\rangle_0=1/2$. The following calculation gives the
uniform susceptibility through $\beta^5$ and the heat capacity through
$\beta^6$.

```python
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_planar())
model.add_exchange(glc.neighbours(cell), -1)
calc = glc.high_temperature(model, order=6)
calc.add_observable("x", glc.spin("x"))
result = calc.run()
print(result.susceptibility("x").coefficients)  # starts with 0, 1/2, 1
print(result.heat_capacity().coefficients)
```

The [classical guide](docs/python/classical.md) also covers conversion
from a quantum model, higher field derivatives and spatial correlations.

### Alternating Heisenberg chain

Use a two-site cell with strong exchange 1 inside each dimer and weak
exchange 0.3 between dimers. Grouping the two sites puts the strong bond
in $H_0$. At $\lambda=0$ each dimer has a singlet ground state and a
triplet at excitation energy 1.

```python
import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
model.add_exchange(b, a, [1], 0.3)

calc = glc.local_product(model, blocks=[[a, b]], order=4)
calc.add_excitations(levels="lowest_multiplet")
calc.add_dynamical_structure_factor({"sz": glc.spin("z")})
result = calc.run()

print(result.energy.coefficients)
edge, = result.spectrum([[0.5]], at=1)
triplet, = edge.levels
print(triplet.energy, triplet.multiplicity, triplet.weight("sz"))
```

The constant term in the energy is $-3/8$ per spin. The momentum argument
of `spectrum` is in reciprocal lattice units. At the zone boundary, the
fourth-order hopping series gives three degenerate modes at energy 1.16117
in units of the strong exchange.

The [Python guide](docs/python-interface.md)
covers site coordinates, exchange tensors, observables and saving results.
Use the [Python API index](docs/python/api.md) to look up a method or keyword,
the [input guide](docs/python/migration.md) for native files and the
[example catalogue](examples/python/) for other models.

## C++ library

The native interface takes a `glc::Model`, an observable and an expansion
order. This is the square-lattice calculation above with the two distinct
nearest-neighbour bonds listed explicitly.

```cpp
#include <glc/expansions.hpp>
#include <iostream>

int main() {
    glc::Model model;
    model.dimension = 2;
    model.atoms.resize(1);
    model.atoms[0].twice_spin = 1;

    const glc::Tensor exchange = glc::Tensor::Identity();
    model.bonds.push_back({0, 0, {1, 0, 0}, exchange});
    model.bonds.push_back({0, 0, {0, 1, 0}, exchange});

    const auto mz = glc::spin_observable(model, glc::Vec3::UnitZ());
    const auto result = glc::high_temperature(model, mz, 4);
    std::cout << result.heat_capacity.c[2] << " "
              << result.susceptibility.c[1] << "\n";  // 0.375 0.25
}
```

Save this as `main.cpp` alongside a checkout named `glc/`. Add the library
to your CMake project with the following `CMakeLists.txt`.

```cmake
cmake_minimum_required(VERSION 3.20)
project(square LANGUAGES CXX)
add_subdirectory(glc EXCLUDE_FROM_ALL)
add_executable(square main.cpp)
target_compile_features(square PRIVATE cxx_std_20)
target_link_libraries(square PRIVATE glc_core)
```

Build and run the example with `cmake -S . -B build`,
`cmake --build build --target square` and `./build/square`.

[`glc::Series`](include/glc/series.hpp) stores coefficients in increasing
order in `c`. Native extensive quantities are normalized per translation
cell. The spin API uses `twice_spin` for $2S$ and fractional site positions.
Python accepts the physical spin and uses Cartesian positions by default.

Use [`glc::zero_temperature`](include/glc/expansions.hpp) with a
[`glc::Reference`](include/glc/model.hpp) for Ising or high-field series.
For composite sites, pass a [`glc::OperatorModel`](include/glc/local_system.hpp)
to [`glc::local_expansion`](include/glc/local_clusters.hpp). For numerical
cluster sums, pass the same operator model and a `glc::NLCERequest` to
[`glc::nlce`](include/glc/nlce.hpp). Applications
using the same JSON inputs as the command line can link `glc_json` and call
[`glc::run_json`](include/glc/json_api.hpp).

## Command line

Build the executable and run a [JSON model](examples/native/heisenberg_square.json)
from the repository root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target glc
./build/glc run examples/native/heisenberg_square.json --order 4 --no-symmetry > square.json
```

`run` sends progress to standard error. The file `square.json` contains
the coefficients, their normalization and the known order of each series.
Follow the [command-line tutorial](docs/python/migration.md#run-a-calculation-from-the-command-line)
to fit the heat capacity from this file and evaluate a saved spectrum.
The [native inputs](examples/native/) include anisotropic magnets,
frustrated lattices and multi-sublattice reference states.

## Scope and limitations

- The [numerical linked-cluster expansion](docs/python/nlce.md)
  computes thermal observables and static response by diagonalizing open
  clusters. Ground-state calculations require a unique ground state on
  every cluster. Quenches start from pure product states and use a
  time-independent Hamiltonian. [Euler and Wynn transformations](docs/python/extrapolation.md#euler-and-wynn-transformations)
  work on ordinary series and on saved cluster sums.
- Zero-temperature perturbative calculations require a valid reference state. A resonance
  between retained and excluded states can make a particle expansion
  singular. An [isolated pair](docs/python/pairs.md#select-one-family-directly) can sometimes be
  expanded even when the full two-particle sector mixes with higher sectors.
- Perturbative spectra describe the selected one- and two-particle channels.
  A broadened continuum depends on the relative-coordinate cutoff, momentum
  mesh and broadening. Check convergence in each of these parameters.
- GLC budgets memory for cluster storage. There is no default count cap.
  To stop at a chosen count, pass `limits={"max_clusters": 100_000}` in
  Python or `"limits": {"max_clusters": 100000}` in JSON. The
  [memory limits](docs/python/performance.md#diagnose-a-stopped-calculation) still apply.
- Floating point is the default. [Exact rational arithmetic](docs/python/accuracy.md#when-to-request-rational-arithmetic)
  supports selected spin-½ Ising and thermal series. The quantum thermal
  [graph solver](docs/python/abstract-graphs.md#integer-exchange-graphs)
  also supports higher spins and spatial measurements. Exact classical
  thermodynamics allows one source. Classical spatial correlations
  require floating point. Classical dynamics and zero-temperature classical
  expansions are outside the scope of this solver.
- A series can have accurate coefficients and still converge poorly at the
  physical coupling. Compare successive orders and independent extrapolations.

## Tests

From the repository root, build the command-line tool and the native
tests, then run the test suite.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

To include the Python tests, choose a Python environment with pybind11,
pytest and NumPy installed. Use this sequence in place of the one above.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DGLC_BUILD_PYTHON=ON \
    -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

With the Python interface enabled, run the optional
[Lincege.jl graph cross-check](tests/lincege/README.md) with
`cmake --build build --target check_lincege`. Choose `check_lincege_extended`
for higher orders on all eight cases. Both targets require Julia 1.11 or
newer and download their Julia dependencies on first use. The default
build and CTest skip both targets.

## Benchmarks

The [verification collections](https://jeffrau.ca/glc/verification.html) link
to the original literature, reproduction and comparison scripts, and data
for individual calculations. Each inventory with direct comparisons
includes a coverage table with counts by publication.
A comparison covers only the quantities and orders listed for that calculation.

The [regression fixtures](tests/fixtures/) are sufficient to run the tests
in this repository offline once the build dependencies are installed.

## Licence and data

GLC, its documentation and the reproduction and comparison scripts are
available under the [MIT License](LICENSE).

GLC claims no copyright over numerical data or bibliographic metadata.
When using published results, please cite the original papers linked in
the [verification collections](https://jeffrau.ca/glc/verification.html).
