# Frequency moments at high and infinite temperature

[Python guide](../python-interface.md) · [Model and probe conventions](observables.md) · [Thermal response](response.md)

Use `glc.frequency_moments` to compute short-time derivatives of correlation
functions or moments of their spectra at $\beta=0$. The expansion variable is
time. Use [high_temperature](references.md#high-temperature-expansion) for a series in
inverse temperature. For a series in the Hamiltonian parameter at zero
temperature, see [experimental ground-state moments](ground-moments.md).

## Thermal series

Use a normal high-temperature expansion and choose the frequency powers
independently of the thermal order. For example, to compute the fourth
moment through $\beta^4$ together with the first and zeroth moments,

```python
import glc

single = glc.model()
single.add_spin(0.5, field=[0, 0, 2])
thermal = glc.high_temperature(single, order=4)
thermal.add_frequency_moments({"x": glc.spin("x")}, powers=[0, 1, 4])
result = thermal.run()
fourth = result.frequency_moment("x", 4, momentum=[0])
assert fourth.coefficients == (4, 0, 0, 0, 0)
assert result.frequency_moment_at("x", 1).coefficients[:2] == (0j, 0.5+0j)
```

```text
calc.add_frequency_moments(probes, *, powers)
r.frequency_moment(first, power, second=None, *, momentum=(0,), per='site')
r.frequency_moment_at(first, power, second=None, *, delta=(0,), connected=True)
```

Each coefficient multiplies an ordinary power of $\beta$. The moment at
separation $R$ is

$$
M_k^{AB}(R)=\langle A_0^\dagger\,\mathrm{ad}_H^k(B_R)\rangle_\beta
-\delta_{k0}\langle A_0^\dagger\rangle_\beta\langle B_R\rangle_\beta,
\qquad \mathrm{ad}_H(B)=[H,B].
$$

An initial eigenstate $i$ and final state $j$ contribute the signed energy
difference $(E_j-E_i)^k$ weighted by the population of $i$. Even a diagonal
spectrum can have odd moments. In the example $M_1=\tfrac12\tanh\beta$.
The powers are raw moments, with no division by intensity or factorial.
Power zero is the ordered equal-time covariance. For a full real-space
product pass `connected=False`. The second operator is translated by `delta`.

Supply named Hermitian spin, moment, matrix or bond probes on ordinary spins
or local systems. Combine channels using complex weights when reading the
result. The Fourier phase is $+2\pi i\,q\cdot(R+r_B-r_A)$. A single
Fourier probe returns a real `Series`. Mixed and real-space calls return
`ComplexSeries`. Use `per="cell"` when no physical spin count is defined.
Saving the result preserves the component pairs for new momenta.

The optional [abstract graph solver](abstract-graphs.md#exact-spatial-rows-and-frequency-moments)
shares the trace across powers. It supports spin and moment probes with
floating or rational arithmetic on its zero-field exchange models.
Rational real-space results keep exact coefficients. The limit on $N+k$
for the integer kernel is 16 for spin ½ and 12 for spin 1 and above.
The local spin product kernel supports $N+k$ through 12.

With the default solver each requested power runs a marked cluster calculation. A coefficient at
$\beta^n$ uses $n+k$ Hamiltonian factors, plus the two probes. The combined
order limit is 32. Dense finite traces and support growth usually limit the
calculation much earlier. Request only the powers needed. Floating and
quad quantum calculations are supported. For $\beta=0$ alone the dedicated
infinite-temperature calculation below is substantially cheaper.
[Tests](../../tests/test_thermal_moments.py) compare the thermal series to
Boltzmann-weighted spectral sums on a seven-site ring and a three-level site.

## Quantum Fisher information

For a thermal state and a Hermitian generator $A$, GLC uses the
symmetric logarithmic derivative (SLD) convention for a unitary rotation.
With $p_i=e^{-\beta E_i}/Z$ the extensive quantity is

$$
F_Q(A)=2\sum_{i,j}\frac{(p_i-p_j)^2}{p_i+p_j}\,|A_{ij}|^2.
$$

The default result is per spin. A conserved generator gives zero even
when its static susceptibility is nonzero. See
[Hauke et al.](https://doi.org/10.1038/nphys3700) for the connection to
the dissipative response.

```python
import glc

chain = glc.model()
a = chain.add_spin(.5)
chain.add_exchange(a, a, [1], 1)
calc = glc.high_temperature(chain, order=8, algorithm="abstract_graphs",
                            arithmetic="rational")
calc.add_quantum_fisher_information({"z": glc.spin("z")})
result = calc.run()
staggered = result.qfi("z", momentum=[.5])
assert staggered.coefficients_text[:5] == ("0", "0", "1/2", "1/8", "-19/96")
assert not any(result.qfi("z").coefficients)
neighbours = result.qfi_at("z", delta=[1])
```

To see how far this series takes you on cooling, follow the
[staggered QFI tutorial](thermal-qfi.md). It compares partial sums and
individual Padé fits from a single order-16 calculation.

```text
calc.add_quantum_fisher_information(probes)
r.qfi(first, second=None, *, momentum=(0,), per='site')
r.qfi_at(first, second=None, *, delta=(0,))
r.quantum_variance(name, *, momentum=(0,), per='site')
```

Supply the probes once as a mapping of names to Hermitian generators.
`r.qfi` uses the same component selectors and Fourier convention as the moments.
For a general Fourier operator $A_q=C+iD$, with $C,D$ Hermitian, the
result is $F_Q(C)+F_Q(D)$. A real staggered generator counts once.
With two channels, the result is the sesquilinear Fisher matrix element,
with the first channel conjugated. `r.qfi_at`
returns the displacement row without a cell divisor. The second operator
is displaced. Saved results can be projected at new momenta.

Use the default solver for arbitrary exchange, fields, local spaces,
blocks and bond operators. Use `per="cell"` when the number of physical
spins is unspecified. Floating and quad thermal clusters accept the same
Hermitian probes as thermal moments. The optional
[abstract graph solver](abstract-graphs.md) accepts spin and magnetic
moment probes with floating or rational arithmetic. Exact displacement
rows and real sign projections retain rational coefficients. General
Fourier phases are evaluated numerically.

The returned series includes $\beta^N$ for a request of order $N$. The
constant and linear coefficients vanish. GLC weights the traces
$\mathrm{Tr}[(-H)^r A(-H)^s B]$ by the coefficients of
$2(e^x-e^y)^2/(e^x+e^y)$ at $r+s\le N$, then divides by the cluster
partition function before linked subtraction. Only the final series in
$\beta$ is stored. This avoids both a spectrum reconstruction and a
separate solve for each moment. On ordinary clusters the trace uses
three dense matrices per active block. The work to advance the two
powers grows quadratically in $N$ for a fixed block.

An independent check with the raw moments above gives

$$
F_Q=\beta^2 M_2-\frac{\beta^4}{6}M_4
+\frac{17\beta^6}{720}M_6-\frac{31\beta^8}{10080}M_8+O(\beta^{10}).
$$

For a real-space Hermitian channel at general $q$, average the moments at
$q$ and $-q$ first. Only terms through $\beta^{N-k}$ are needed from
$M_k$. The static Kubo response by itself cannot determine the QFI.

For [quantum variance](https://arxiv.org/abs/1509.06741), request a
named source with `add_expectation({name: probe})`, then call
`add_covariances()` and `add_susceptibility(name, spatial=True)`.
Then `r.quantum_variance(name, momentum=q)` returns the symmetrized
connected variance minus $\chi(q)/\beta$ through $\beta^{N-2}$. For
$q=0$ a uniform susceptibility suffices. This is a separate quantity.

For pure ground states, request `add_static_structure_factor(probes)`.
The same `qfi` and `qfi_at` readers then use four times the symmetrized
connected covariance. No additional ground-state calculation is needed.

## Spin autocorrelation and pair correlations

```python
import glc

m = glc.model()
a = m.add_spin(0.5)
m.add_exchange(a, a, [1], -2)
calc = glc.frequency_moments(m, order=16)
calc.add_observable("z", glc.spin([0, 0, 2]))
r = calc.run()

onsite = r.frequency_correlation("z")
neighbour = r.frequency_correlation("z", delta=[1])
uniform = r.frequency_moments("z", momentum=[0])
zone_edge = r.frequency_moments("z", momentum=[0.5])
print(onsite.real[::2])
assert onsite[16] == 5522663076
assert neighbour[2] == -2
assert uniform == (1,) + (0,)*16
assert zone_edge[2] == 8
```

Here $H=-\tfrac12\sum_i \boldsymbol{\sigma}_i\cdot\boldsymbol{\sigma}_{i+1}$
and $A_i=\sigma_i^z$. GLC uses spin operators $S=\sigma/2$. The factors in
the exchange and the probe convert both conventions. At $q=0$ the
total spin component is conserved, so every positive moment vanishes.
The local spin still fluctuates. At $q=1/2$ neighbouring sites enter with
opposite signs.

This is the normalization of Table I in [Roldan, McCoy and Perk,
Physica A 136, 255 (1986)](https://doi.org/10.1016/0378-4371(86)90254-2).
The [regression test](../../tests/test_frequency_moments.py) checks every
printed entry at separations zero through eight on both backends.

## What is returned

Let $L B=[H,B]$ and $\langle X\rangle_\infty=\mathrm{Tr}(X)/\mathrm{Tr}(I)$.
For two individual components in cells $0$ and $R$, entry $k$ is

$$
M_k^{AB}(R)=\langle A(0)^\dagger L^k B(R)\rangle_\infty
=\frac{1}{D}\sum_{m,n}A_{mn}^*B_{mn}(E_m-E_n)^k.
$$

Here $D$ is the total Hilbert-space dimension in a finite-system check.
With $\hbar=1$, the coefficient of $t^k$ in
$\langle A^\dagger(t)B(0)\rangle_\infty$ is $(-i)^k M_k/k!$.
The returned tuples contain the **raw** moments. There is no division
by $M_0$, factorial, or frequency scale. Odd moments can be nonzero for
different probes, complex combinations or directed correlations.

```text
glc.frequency_moments(m, *, order, backend=None, blocks=None, block_origins=None, limits=None, arithmetic=None)
r.frequency_correlation(first, second=None, delta=(0,), *, connected=False)
r.frequency_moments(first, second=None, *, momentum=(0,), per='site')
```

- `order` is the highest frequency power. The tuple includes powers
  zero through `order`. A single calculation stores all translations with
  a nonzero connected contribution through that order.
- Both methods return complex values. Use `.real` or `.imag` to select
  one part at every power. For example, `onsite.real[::2]` selects the
  real parts at even powers. Cross moments can have imaginary odd powers.
- Attach probes with `calc.add_observable(name, op)` or a mapping. Omitting
  `second` repeats the first probe. A name sums the components in a cell.
  Select one physical spin with `("z", a)` or use a component index from
  `r["frequency_moments"]["components"]`. Complex linear combinations such as
  `{"x": 1, "y": 1j}` conjugate the coefficients on the left.
- `frequency_correlation` translates the **second** probe by the integer
  cell vector `delta`. It gives the full product, with no cell-size divisor.
  Set `connected=True` to subtract $\langle A\rangle^*\langle B\rangle$
  at order zero. Higher orders are unchanged.
- `frequency_moments` gives the connected Fourier sum, using
  $e^{2\pi i q\cdot(R+r_B-r_A)}$ for each component pair. It includes
  physical offsets and bond midpoints. Use `per="cell"` for a cell total.
  The default divides by the physical spin count. In a model without a
  specified spin count use `per="cell"`.
- Save and reload with `r.save(path)` and `glc.Result.load(path)`.
  For grouped sites keep the [site map](results.md) with the result.
  No further solve is needed to vary the momentum or separation.

## Matrix sites, blocks and products

```python
levels = glc.model()
a = levels.add_local([[0,0,0], [0,2,0], [0,0,5]],
                     {"raise": [[0,0,0], [0,0,0], [1,0,0]]},
                     v=[[1,0,0], [0,0,0], [0,0,0]])
calc = glc.frequency_moments(levels, order=5)
calc.add_observable("transition", glc.operator(a, "raise"))
levels_result = calc.run()
transition = levels_result.frequency_moments("transition", per="cell")
assert transition == tuple(4**k/3 for k in range(6))
```

The probe takes state zero to state two. Both onsite matrices contribute
to $H$, so the transition energy is $5-1=4$. Each initial state has
probability $1/3$. A non-Hermitian local probe is allowed. The Hamiltonian
must be Hermitian.

Matrix sites, spin blocks and hybrid models select the local representation
automatically. Use [named products](observables.md#operators-on-general-local-spaces)
for two-site insertions. For spin models, `backend="local"` provides a second
input route. Pass `blocks=[[a, b], ...]` to group spins. All physical
exchanges enter the same Hamiltonian, including bonds within a block.
The [translated block convention](references.md#dimers-across-a-cell-boundary)
applies to the operator positions.

## How the calculation scales

Under the normalized trace, $L$ is self-adjoint. Write $Q_p=(iL)^p Q$.
Then $M_{2p}=\langle A_p^\dagger B_p\rangle_\infty$ and
$M_{2p+1}=-i\langle A_p^\dagger B_{p+1}\rangle_\infty$. Order 16
therefore takes eight commutators per probe. The engine stores sparse
products of orthogonal local operators. Only Hamiltonian terms touching
their support enter each step. Matching products contribute to the
trace, with the translation difference determining $R$. No finite
simulation box or spectral broadening is required.

This implementation uses one worker and floating arithmetic. It uses
translations and does not require spin conservation. The main cost is
the number of distinct operator products, which can grow rapidly with
coordination, local dimension and order. Inspect
`r["frequency_moments"]["strings"]` for the counts modulo translation and
`translated_strings` for counts including distinct origins and probes at
each depth. The progress callback receives the depth and number of
distinct products modulo translation.

`limits={"max_support_workspace_bytes": ...}` bounds the sparse layers,
cached local actions and trace accumulators. `peak_workspace_bytes` reports
their measured peak allocation. Model matrices, output and interpreter
overhead are separate. The calculation fails on exhaustion. It never
truncates the operator basis to fit. At high order, near-cancelling spatial
sums can lose precision. Compare to a conserved channel or small finite
system where possible.

The C++ entry points in [frequency_moments.hpp](../../include/glc/frequency_moments.hpp)
accept a spin model or a local model compiled with `thermal=true`. For the
[CLI](migration.md#run-a-calculation-from-the-command-line), save `glc.native_input(calc.request())`
as JSON and pass the file to `./build/glc run`. The
`frequency_moments` result contains the connected real-space rows and
the component means used to recover the full zeroth moment.
