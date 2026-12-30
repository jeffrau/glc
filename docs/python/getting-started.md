# 1. First calculations with GLC

[Python guide](../python-interface.md) · Next [Building Hamiltonians](hamiltonians.md)

Compute the heat capacity and susceptibility of a square antiferromagnet,
then use the same Python interface to find the triplet dispersion of an
alternating chain. Both examples use spin $1/2$, zero applied field and
fourth-order expansions. They need only GLC and the Python standard library.

## Install and check the package

If you already have the source code, go straight to the
[standard build](#standard-build) or [quadruple precision and GMP](#quadruple-precision-and-gmp).

### Install the prerequisites

Choose the commands for your system. They include the GMP development
headers so you can build either the standard or the full package.

**Ubuntu or Debian**

```sh
sudo apt update
sudo apt install git build-essential cmake ninja-build \
    python3-dev python3-venv libeigen3-dev libboost-dev \
    nlohmann-json3-dev libgmp-dev
```

**Arch Linux**

```sh
sudo pacman -S --needed git base-devel cmake ninja python python-pip \
    eigen boost nlohmann-json gmp
```

**macOS** with the Xcode Command Line Tools and [Homebrew](https://brew.sh/)

```sh
brew install git python cmake ninja eigen boost nlohmann-json gmp
```

### Clone GLC

Open a terminal in the directory where you want to keep the source code.

```sh
git clone https://github.com/jeffrau/glc.git
cd glc
```

Choose **one** build below. The installer creates or reuses `.venv` in the
checkout, builds the Python package and checks the result.
The [installer](../../install) builds the Python package from the checkout.
For the separate `glc` executable, follow the [command-line instructions](migration.md#run-a-calculation-from-the-command-line).

### Standard build

This is enough for both examples on this page. It requires Python 3.10
or later, a C++20 compiler and CMake 3.20 or later.

```sh
./install
```

### Quadruple precision and GMP

This command works for a fresh installation or an existing standard build.

```sh
./install --full
```

Look for `Quad True GMP True`. For just one option, use `./install --quad`
or `./install --gmp`. Quad requires a C++23 compiler and standard library
with `std::float128_t` support. If the compiler fails that check, you can
still use GMP alone.

If CMake reports `Could NOT find Boost`, install the development headers
with `boost` on Arch or macOS, or `libboost-dev` on Ubuntu and Debian.
The Arch package `boost-libs` contains only the runtime libraries.

### Check the installation

In the `glc` directory, activate the environment and start Python. Repeat
these two commands when you open a new terminal.

```sh
. .venv/bin/activate
python
```

Run the Python blocks in order in the same session. The package is called
`general-linked-cluster` and you import it as `glc`.

If you update the source, run the installer again and restart Python.
The flags below show which optional features your build includes.

```python
import glc

print("OpenMP", glc.has_openmp, "spglib", glc.has_spglib, "GMP", glc.has_exact)
print("Quadruple precision", glc.has_quad)
print("XDiag", glc.has_xdiag, "thermal oneMKL", glc.has_nlce_mkl)
print("CUDA build", glc.has_nlce_cuda, "device available", glc.nlce_cuda_available())
```

OpenMP enables parallel workers and spglib enables automatic spatial
symmetry detection. Select [quadruple precision](accuracy.md#quadruple-precision)
with `arithmetic="quad"` or [exact rational arithmetic](accuracy.md#check-the-coefficients-exactly)
with `arithmetic="rational"` in a supported calculation. The default
arithmetic stays the same in every build.

`--full` adds quad and GMP. [XDiag](nlce.md#optional-xdiag-solver),
[oneMKL](nlce.md#optional-onemkl-eigensolvers) and [CUDA](nlce.md#optional-cuda-eigensolvers-and-measurements)
have separate build options. A CUDA build can run on a machine without
a visible GPU. Neither example below needs any of these options.

## A square antiferromagnet at high temperature

Take one spin per cell and nearest-neighbour exchange $J=1$. Measure
energies in units of $J$, so the numerical value of $\beta J$ is the
argument passed to each thermal series. Introduce a source $h$ in energy
units to define the uniform spin susceptibility,

$$
H(h)=J\sum_{\langle i j\rangle}\mathbf S_i\cdot\mathbf S_j-h M_z,
\qquad M_z=\sum_i S_i^z,\qquad
\chi=\left.\frac{1}{N}\frac{\partial\langle M_z\rangle}{\partial h}\right|_{h=0}.
$$

The four neighbours of each site give two bonds per cell because each bond
has two endpoints. `glc.neighbours` supplies one orientation of each bond.

```python
square = glc.unit_cell([1, 0], [0, 1])
square.add_site([0, 0])
links = glc.neighbours(square)
print(len(links))                         # 2

magnet = glc.model(square, spin=0.5)
magnet.add_exchange(links, 1)

sz = glc.spin("z")
calc = glc.high_temperature(magnet, order=4)
calc.add_observable("mz", sz)
result = calc.run(threads=1)
```

`glc.spin` specifies the spin projection. Use `glc.moment` for a magnetic
moment including the local $g$ tensor and $\mu_B$. The string `"mz"` is
the name you give this measurement. GLC computes its response at zero
source without taking differences between runs at small fields.

For the staggered susceptibility on the same **one-site cell**, request
[spatial response](response.md#static-susceptibility-at-any-momentum)
before running. You can then read both the uniform and staggered response
from one calculation.

For values at specific temperatures, the [first NLCE calculation](nlce.md#a-first-calculation)
uses this same model and probe. There, order counts sites in the largest
cluster. Here it counts powers of $\beta$ in $\ln Z$.

### Read the coefficients

```python
cv = result.heat_capacity()
chi = result.susceptibility("mz")
print(cv.variable, cv.order, cv.coefficients)
print(chi.variable, chi.order, chi.coefficients)
print(result.energy.order, result.entropy().order)
```

The first two lines give

```text
beta 4 (0.0, 0.0, 0.375, 0.1875, -0.1640625)
beta 3 (0.0, 0.25, -0.25, 0.125)
```

Each `Series` stores ordinary Taylor coefficients. Entry zero is the
constant term. Entry $n$ multiplies $\beta^n$ with no additional factorial.
The last known power is `series.order`. A missing higher power is unknown.

| Quantity per spin | Call | Highest known power of $\beta$ |
|---|---|---|
| Log partition function | `result.log_partition()` | 4 |
| Energy | `result.energy` | 3 |
| Heat capacity in units of $k_B$ | `result.heat_capacity()` | 4 |
| Entropy in units of $k_B$ | `result.entropy()` | 4 |
| Spin susceptibility | `result.susceptibility("mz")` | 3 |

These orders follow from the derivatives of $L=\ln Z/N$. The energy
$-\partial_\beta L$ loses one power. The factor of $\beta^2$ in
$C/(Nk_B)=\beta^2\partial_\beta^2 L$ restores both powers lost to
differentiation. The susceptibility $\beta^{-1}\partial_h^2 L$ loses
one power through the prefactor.

Two coefficients are particularly easy to check. At infinite temperature
$\langle (S^z)^2\rangle=1/4$, giving the Curie term $\beta/4$. A single
bond has energies $-3/4$ and $1/4$ with multiplicities one and three.
Its mean is zero and its mean square is $3/16$. Distinct bonds have zero
covariance at infinite temperature, so two bonds per spin give
$C/(Nk_B)=3\beta^2/8+\cdots$.

### Evaluate the polynomial

```python
beta = 0.2
print(cv(beta), chi(beta))              # 0.0162375, 0.041
print(result.describe())
```

Calling a series evaluates its truncated polynomial. Here $k_B T=5J$.
The last retained term alone cannot establish how far the series converges.
`describe()` reads the saved metadata and reports the expansion, known
orders, measurements and available analysis methods. Use
`result.series_names` for the full list of stored keys.

## One alternating chain, two expansions

Let a cell of length one contain spins $a$ and $b$ at positions 0 and
$1/2$. Set the strong exchange to 1 and the weak exchange to 0.3,

$$
H=\sum_R\left(\mathbf S_{Ra}\cdot\mathbf S_{Rb}
+0.3\,\mathbf S_{Rb}\cdot\mathbf S_{R+1,a}\right).
$$

The shift in `add_exchange` translates the second endpoint. Keep the
handle returned for the strong exchange so we can measure its energy.

```python
chain = glc.unit_cell([1])
a = chain.add_site([0])
b = chain.add_site([0.5])
m = glc.model(chain, spin=0.5)
strong = m.add_exchange(a, b, [0], 1)
weak = m.add_exchange(b, a, [1], 0.3)
```

### Uniform and staggered susceptibilities

The high-temperature expansion traces over the full Hamiltonian.
The two probes couple to $S_a^z+S_b^z$ and $S_a^z-S_b^z$ in every cell.

```python
hot = glc.high_temperature(m, order=4)
hot.add_observable({
    "uniform": sz,
    "staggered": glc.spin("z", weights={a: 1, b: -1}),
})
thermal = hot.run(threads=1)
uniform = thermal.susceptibility("uniform")
staggered = thermal.susceptibility("staggered")
print(uniform.coefficients[:3])         # (0.0, 0.25, -0.08125)
print(staggered.coefficients[:3])       # (0.0, 0.25,  0.08125)
print(thermal.susceptibility("uniform", per="cell").coefficients[1])  # 0.5
```

Both probes have the same Curie coefficient per spin. Antiferromagnetic
exchange suppresses the uniform response and enhances the staggered one.
A cell contains two spins, so the response per cell is twice as large.

### Start from isolated dimers

For the ground state, group $a$ and $b$ into one block. GLC diagonalizes
the internal exchange to construct the local basis. The unperturbed
ground state is a product of singlets. The perturbation connects dimers,

$$
H(\lambda)=H_0+\lambda V,\qquad
H_0=\sum_R\mathbf S_{Ra}\cdot\mathbf S_{Rb},\qquad
V=0.3\sum_R\mathbf S_{Rb}\cdot\mathbf S_{R+1,a}.
$$

The factor 0.3 is already in $V$. Evaluate at $\lambda=1$ for the physical
chain. Evaluating at 0.3 would give a weak exchange of 0.09.

```python
cold = glc.local_product(m, blocks=[[a, b]], order=4)
cold.add_observable("strong", glc.bond_energy(strong))
cold.add_excitations(levels="lowest_multiplet")
cold.add_static_structure_factor({"sz": sz})
cold.add_dynamical_structure_factor({"sz": sz})
print(cold.describe())
ground = cold.run(threads=1)

print(ground.energy.variable, ground.energy.order)  # lambda 4
print(ground.energy.coefficients[0])               # -0.375 per spin
print(ground.energy_per_cell.coefficients[0])      # -0.75 per dimer
print(ground.expectation("strong", per="cell").coefficients[0])
print(ground.physical_correlation("sz", a, b)[0])
```

At $\lambda=0$ the strong bond contributes the entire dimer energy,
$-3/4$. Its three spin components contribute equally, so the last line
gives $\langle S_a^z S_b^z\rangle=-1/4$. That call returns a tuple of
complex coefficients. The static probe supplies the equal-time data.
The dynamical probe supplies amplitudes for the excitation spectrum.
For energies alone you can omit both structure factor requests.

### Dispersion coefficients and energies

Momentum is in reciprocal lattice units of the two-spin cell.
The zone boundary $q=1/2$ corresponds to wavevector $\pi$ along the chain.

```python
edge = [0.5]
branch, = ground.branches(edge)
print(branch.multiplicity, branch.energy.coefficients)
for coupling in (0, 1):
    point, = ground.spectrum([edge], at=coupling)
    triplet, = point.levels
    print(coupling, triplet.energy, triplet.multiplicity)
```

The triplet is threefold degenerate. The one branch has the fourth-order
energy series, in units of the strong exchange,

$$
\Delta(1/2,\lambda)
=1+0.15\lambda+0.01125\lambda^2-0.000084375\lambda^4+O(\lambda^5).
$$

`branches(q)` computes the formal eigenvalue series from the hopping
coefficients at one momentum. `spectrum([q], at=x)` evaluates the truncated hopping matrix at the
specified $\lambda$ and diagonalizes it. At zero coupling the three
energies are all 1. At physical coupling they are all 1.161165625.
In a multiband system, diagonalizing a truncated matrix can generate
higher powers than those known in a formal eigenvalue series.

### Save once and change the momentum

Run this block in a writable directory. It creates `chain.json` and
`chain.json.sites.json`. Keep them together. The second file records how
the original spins sit inside the blocks.

```python
ground.save("chain.json")
loaded = glc.Result.load("chain.json")
print(loaded.describe())
print(loaded.physical_correlation("sz", 0, 1)[0])
path = [[0], [0.25], [0.5]]
points = loaded.spectrum(path, at=1)
for point in points:
    triplet, = point.levels
    print(point["q"], triplet.energy)
```

The saved result uses the original zero-based site indices 0 and 1 in
place of the Python handles `a` and `b`. The correlation still starts at
$-1/4$. The fourth-order energy at $q=0$ is 0.81698828125. Changing the
path reuses the saved hopping and amplitudes without solving clusters
again.

Next, [build a Hamiltonian](hamiltonians.md) with bond-dependent exchange,
local fields, higher spins or finite matrices, and [choose a reference](references.md).
