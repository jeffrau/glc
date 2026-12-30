# 5. Accuracy and computational cost

[Python guide](../python-interface.md) · [Extrapolation](extrapolation.md) · [Planning a run](performance.md)

How reliable is a heat capacity computed to twelfth order? At high
temperature we can check the coefficients using rational arithmetic.
At lower temperature the same coefficients can give a negative heat
capacity. To tell these problems apart, we will calculate the same
quantity three ways on a chain where we also know the thermodynamics.

| Question | Check |
|---|---|
| Did rounding or cancellation change a coefficient? | [Use rational arithmetic](#check-the-coefficients-exactly) for a supported calculation, then compare at every known power. |
| Which powers survive a transformation? | [Track the known order](#arithmetic-with-a-known-order) through differentiation, inversion and multiplication. |
| Are the last few terms useful at my temperature? | [Compare truncations](#an-independent-thermodynamic-check) with an independent calculation. |
| Can I supply the low-temperature behavior? | [Continue the entropy](#entropy-continuation) and test an observable that was left out of the fit. |
| Does an extrapolation cross a pole? | [Inspect approximants](extrapolation.md), vary their degrees and compare input orders. |
| Can I afford the next order? | [Benchmark adjacent orders](performance.md) with the intended observables and worker count. |

## The XX chain

Use a spin-half chain with $J=1$, zero field, one link per cell and
$k_B=1$. The Hamiltonian is

$$
H=\sum_j(S_j^xS_{j+1}^x+S_j^yS_{j+1}^y).
$$

All thermodynamic quantities below are per spin. We will use
$\ell=\ln Z/N_s$ and $c=C/(N_s k_B)$. Run the blocks on this page in
order. An installation without GMP can skip the guarded rational block.

```python
import math
import glc

chain = glc.model()
a = chain.add_spin(0.5)
chain.add_exchange(a, a, [1], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])

def thermal(n, arithmetic="floating"):
    calc = glc.high_temperature(chain, order=n, arithmetic=arithmetic, symmetry=False)
    return calc.run(threads=1)

hot = thermal(12)
heat = hot.heat_capacity()
ell = hot.log_partition()
print(heat.name, heat.variable, heat.normalization)
print(heat.order, heat.coefficients[:5])
```

The leading terms are $c=\beta^2/8-3\beta^4/128+\cdots$.
On one bond the exchange swaps antiparallel spins with amplitude
$1/2$. At infinite temperature the probability of an antiparallel
pair is $1/2$. Squaring the matrix element gives a contribution
$(1/2)(1/2)^2=1/8$ to the energy variance per spin. Products on
distinct bonds have zero trace at this order.

## Quadruple precision

When large cluster contributions nearly cancel, roundoff can dominate a
small linked weight. Set `arithmetic="quad"` to use IEEE binary128 for
the entire expansion. This includes the finite solves, connected weight
subtractions, lattice sums and native spectral calculations. It works
with the standard quantum and classical series, including local
products and arbitrary exchange tensors. [Abstract graphs](abstract-graphs.md)
and [NLCE](nlce.md#dense-diagonalization-precision) have separate precision options. All the usual symmetry,
resonance and cancellation checks remain active.

The optional build needs C++23 `std::float128_t`, the corresponding
math and character conversions, and Eigen support. CMake checks these
by compiling and linking a small test. From the `glc` directory,
[enable both quadruple precision and GMP](getting-started.md#quadruple-precision-and-gmp)
for the examples in this chapter.

```sh
./install --full
. .venv/bin/activate
```

For quadruple precision alone, use `./install --quad`. Restart Python
after rebuilding so it loads the new extension.

The XX chain above gives a check that is independent of the input
precision. All its couplings are integers.

```python
from decimal import Decimal, localcontext
if glc.has_quad:
    quad = thermal(8, arithmetic="quad")
    assert quad["arithmetic_significand_bits"] == 113
    with localcontext() as ctx:
        ctx.prec = 45
        c4 = quad.heat_capacity().coefficients_decimal[4]
        assert abs(c4 + Decimal(3) / 128) < Decimal("1e-30")
    quad.save("xx-quad.json")
    loaded = glc.Result.load("xx-quad.json")
    assert loaded.to_decimal_dict() == quad.to_decimal_dict()
```

Use the same keyword on `glc.high_field`, `glc.ising`,
`glc.local_product`, `glc.frequency_moments` or `glc.run`. A request
for an unavailable backend raises an error. The CLI accepts
`./build/glc run model.json --arithmetic quad` when you [build the executable](migration.md#run-a-calculation-from-the-command-line)
with `-DGLC_WITH_QUAD=ON`. Native JSON uses
`expansion.arithmetic`. In C++ link `glc_json`, check `glc::has_quad()`
and pass the request text to `glc::run_json_string`. The existing
DOM-returning API uses double for floating JSON numbers. Use
`glc::quad_json("spectrum", saved_text, options_text)` with, for example,
`{"momenta":[[0]],"at":1}` to evaluate a saved quad result directly.

### Which digits survive

* A Python float has already been rounded. Use `Decimal` or `Fraction`
  for high-precision physical numbers in a request. A native JSON file
  preserves the decimal tokens. Geometry discovery via spglib and
  operators already evaluated numerically in Python retain their
  original input precision.
* `r.save(path)` preserves the decimal digits needed to recover each
  binary128 number. That includes hopping, pair interactions and
  transition amplitudes. `glc.Result.load(path)` can read the file on a
  standard installation. Evaluating new spectra requires the quad
  backend. Use `save` for a reusable result. Passing a float view through
  `json.dumps` can discard digits.
* `r.energy.coefficients` and other convenient numeric views still return
  Python floats. Use `coefficients_decimal` on a scalar series returned
  directly by the solver, or `r.to_decimal_dict()` for the full record.
  The decimal strings round trip to binary128. Their length says nothing
  about the error from cancellation or truncation.
* For infinite-temperature frequency moments in quad mode, the Python
  reader sums the saved real-space coefficients with decimal guard digits
  before converting to Python complex numbers. This also works after
  `Result.load`. At exact quarter turns the Fourier phases are exact signs
  or imaginary units. General phases and user-supplied complex weights
  still have Python floating-point precision.
* Ordinary Python-side series algebra, probe recombination, Padé and
  differential approximants keep their existing analysis precision.
  Set the Python decimal context explicitly when performing your own
  high-precision arithmetic.

The extra compilation roughly doubles the build work. On x86-64 Linux
with a 16-byte `long double`, both real types occupied 16 bytes in our
tests. Runtime depends strongly on how much of the calculation is
matrix arithmetic. Time an intermediate order on your model before
committing to a long run. A useful diagnostic for a single perturbation
scale is to rescale the entire perturbation by a factor $k$ and divide
each coefficient of order $n$ by $k^n$. This check requires scaling
every term in the perturbation, including any counterterm.

For thermal equal-time correlations, rescale all energies together,
including the fields, and keep the probes fixed. The coefficient of
$\beta^n$ scales as $k^n$. For frequency moment $p$ it scales as
$k^{n+p}$ because each commutator inserts one more Hamiltonian.
Compare the rescaled coefficients at the same momentum.

The same $k^n$ rule applies to the order-$n$ coefficient of
`log_partition()` with `backend="local"` and with a model built from
blocks. Scale the exchanges inside each block as well as those between
blocks. A trace can vanish even when its individual diagonal entries are
large. The local solver takes their magnitudes into account when checking
for an imaginary rounding error.

A real expectation can vanish by symmetry even when its individual
trace terms are large. GLC checks the imaginary residue of a thermal
component mean or a diagonal moment against the sum of the term
magnitudes. If symmetry cancels even the sampled matrix entries, the
check allows roundoff at the precision of the matrix contraction. When the
endpoint trace rule predicts an exact zero after cluster subtraction,
the cancellation check includes the corresponding power of the local
energy scale. GLC also uses this scale when checking analytically known
weights and diagonal correlations in the products kernel. A coefficient
of $\beta^n$ in the physical susceptibility contains $n-1$ Hamiltonian
factors for $n \ge 1$ at fixed probes. Ordered cross correlations can
still be complex.

## Check the coefficients exactly

```python
if glc.has_exact:
    exact = thermal(12, arithmetic="rational")
    exact.save("xx-exact.json")
    saved = glc.Result.load("xx-exact.json")
    log_exact = saved.log_partition()
    print(type(saved).__name__, type(log_exact).__name__)
    print(log_exact.coefficients[:3], log_exact.log_offset)
    print(saved.heat_capacity().coefficients[12])
    numeric = log_exact.to_numeric()
    difference = max(abs(a - b) for a, b in zip(
        numeric.coefficients, ell.coefficients, strict=True))
    print(numeric.coefficients[0], difference)
```

With GMP enabled, the restored objects are `ExactResult` and
`ExactSeries`. For this chain the twelfth-order heat-capacity
coefficient is $-7601/1415577600$. The constant of the rational
log-partition polynomial is zero. Its separate `log_offset` is the
pair `(2, Fraction(1, 1))`, meaning $1\log 2$. Include this offset
when comparing entropies. `to_numeric()` restores it in the constant
coefficient and gives a floating `Series` suitable for fitting.

Use `r.series_names` and `r.series(name)` to inspect individual
coefficients by key. For a floating result, `r.coefficients_hex[name]`
and `r.series(name).coefficients_hex` give the same hexadecimal
representation of the stored coefficients. This is useful for checking
whether two saved results contain identical numbers. It cannot recover
precision lost during serialization. For an exact result compare
fractions directly before converting.

### When to request rational arithmetic

| Setting | Scope |
|---|---|
| `arithmetic="rational"` | Requires a build with `glc.has_exact` for new solves. A saved exact result can also be read by the minimal build. |
| Input couplings | Use integers, `Fraction`, finite `Decimal` or rational strings. Numerical positions and `spin=0.5` are allowed. A floating exchange such as `0.1` is rejected. |
| [Classical thermal](classical.md#read-thermodynamics-and-responses) | Unit spins of any dimension with rational couplings, onsite polynomials and embeddings. Use at most one uniform source. Spatial covariances require floating point. |
| [Quantum thermal abstract graphs](abstract-graphs.md#exact-spatial-rows-and-frequency-moments) | Uniform spin from ½ to 50 in half-integer steps, zero field, diagonal XYZ exchange. Exact spin and moment correlations, Kubo responses and thermal frequency moments by displacement. |
| Quantum thermal default | Spin halves with diagonal XYZ exchanges, restricted real onsite terms and at most one source. The energy and source derivatives are known through $\beta^{n-1}$ at requested order $n$. |
| Ising | Spin halves with `algorithm="sites"`, axes along $\pm z$, diagonal XYZ exchange and longitudinal fields. Supports selected expectations and one-flip energies. |
| Other requests | Use floating arithmetic for general fields and tensors, arbitrary local spaces, general equal-time tensors, dynamical weights and interacting pairs. |

For example, write `Fraction(1, 10)` for a tenth of the exchange
energy. Converting a binary float to a fraction after the calculation
cannot verify that the intended input was used. Check the [workspace and storage limits](performance.md#diagnose-a-stopped-calculation)
before increasing the order. A calculation that is exact
through order $n$ has the same truncation problem as its floating
counterpart.

## Arithmetic with a known order

```text
glc.Series(coefficients, *, variable='x', normalization='', name='')
s.evaluate(x)
s.truncate(order)
s.derivative()
s.integral(constant=0)
s.shifted(powers)
s.reciprocal()
s.logarithm()
s.power(exponent)
s.compose(inner)
s.reversion()
```

`Series` stores ordinary Taylor coefficients $a_n$ of $x^n$.
`s.order` is the last **known** power. A trailing zero counts.
`s(x)` and `s.evaluate(x)` evaluate the truncated polynomial at a
real number or a sequence. `truncate(m)` keeps powers zero through $m$
and rejects an increase in order.

The internal energy $e=-\partial_\beta\ell$ is known through order
11. Its negative derivative is the energy variance per spin, known
through order 10. Multiplication by $\beta^2$ gives $c$ through
order 12 again.

```python
internal = -ell.derivative()
variance = -internal.derivative()
rebuilt = variance.shifted(2)
reduced = heat.shifted(-2)
print(internal.order, variance.order, rebuilt.order)   # 11, 10, 12
print(reduced.coefficients[:3])                        # 1/8, 0, -3/128
mismatch = max(abs(x - y) for x, y in zip(
    heat.coefficients, rebuilt.coefficients, strict=True))
print(mismatch)
```

The two estimates of $c$ agree to roundoff. Compare coefficients with
a tolerance when the routes use different floating operations. Check
absolute errors near a zero. A small relative error in a large
coefficient can still become important at large $\beta$.

- `+`, `-`, `*` and `/` combine series in the same variable or a
  series and a real scalar. For series of different orders only the
  common known range is used. The variable label does not check units
  or normalization. Convert per-cell results to the same convention
  before comparing. Derived expressions can lose their original names.
- `shifted(k)` multiplies by $x^k$ and changes the known order by $k$.
  For negative $k$ every discarded coefficient must be exactly zero.
  Even a small roundoff residue raises `ValueError`. If you know a term
  vanishes, set it to zero explicitly before shifting.
  A reciprocal needs a nonzero constant. Divide out any known common
  power of $x$ first.
- `logarithm()` and `power(p)` need a positive constant for a real
  expansion about zero. For example, `(8 * reduced).power(-0.5)`
  begins at 1. Applying the same transformation to `heat` would
  require a singular power at the origin.
- `ComplexSeries` is useful for ordered correlations. Its `real` and
  `imag` parts are real series. See [the spin example](response.md#ordered-products)
  before discarding an imaginary part.

### Invert the energy series

To expand entropy in the energy, use $u=e-e_\infty$, where
$e_\infty=e(0)$. The inverse function $\beta(u)$ exists locally
because $e'(0)=-1/8$. Its integral is the entropy up to a constant
since $ds/de=\beta$.

```python
e_inf = internal.coefficients[0]
shift = internal - e_inf
inverse = shift.reversion()
identity = inverse.compose(shift)
print(identity.coefficients[:5])      # (0, 1, 0, 0, 0)

entropy = inverse.integral(ell.coefficients[0])
in_energy = glc.entropy_energy_series(ell)
print(in_energy.variable, in_energy.order)
print(in_energy.coefficients[:5])     # log(2), 0, -4, 0, -8
```

`reversion` constructs the inverse **function**, requiring zero
constant and a nonzero linear term. `reciprocal` constructs $1/f$.
`outer.compose(inner)` substitutes a series with zero constant into
the outer series. Composing the inverse with the original recovers
$\beta$ through power 11. Integration restores power 12. Here
$s(e)=\log 2-4e^2-8e^4+\cdots$. Use `entropy_energy_series` for
the shifted energy variable and its label. A manual reversion keeps
the original variable label even though the argument has changed.

## An independent thermodynamic check

The XX exchange moves a spin reversal by one lattice spacing with
hopping $1/2$. The one-dimensional Jordan–Wigner transformation
turns this nearest-neighbor problem into free fermions with dispersion
$\epsilon(k)=\cos k$. For each occupied or empty mode the thermal
energy variance is $\epsilon^2/[4\cosh^2(\beta\epsilon/2)]$. Averaging
over the Brillouin zone gives an independent check in the
thermodynamic limit. The code approximates this integral by a periodic
sum. Double `points` to check its precision.

```python
def exact_heat(beta, points=2048):
    step = 2 * math.pi / points
    arguments = (beta * math.cos(step*j) / 2 for j in range(points))
    return math.fsum((x / math.cosh(x))**2 for x in arguments) / points

for beta in (1, 2, 3, 4):
    print(beta, heat.truncate(8)(beta), heat(beta), exact_heat(beta))
```

The nearest singularities in complex $\beta$ arise from the zeros
of $\cosh(\beta\epsilon/2)$ at the band edges. They are at
$\beta=\pm i\pi$. The high-temperature series therefore has radius
$\pi$, although the physical heat capacity is smooth at every
positive temperature. At $\beta=4$ the twelfth-order polynomial gives
$-57.5970$ and the integral gives $0.307308$. More exact arithmetic
cannot make this Taylor expansion converge there.

## Entropy continuation

This approach uses **independent physical inputs**. Assume a known
ground energy $e_0$, zero residual entropy and a gapless law
$c(T)\sim A T^\alpha$ with $\alpha>0$. For the XX chain, filling
the modes with $\cos k<0$ gives $e_0=-1/\pi$. The two Fermi points
have speed 1 and a finite density of states, so $\alpha=1$.
We can test the predicted amplitude against $\pi/3$ from the
low-temperature limit of the same fermion integral.

```text
glc.entropy_energy_series(log_partition)
glc.entropy_regularizer(log_partition, ground_energy, alpha, *, regularization='original')
glc.entropy_pade(log_partition, ground_energy, alpha, numerator_order, denominator_order, *, regularization='original')
```

Let $D=e_\infty-e_0$ and $y=(e-e_\infty)/D$. The physical interval
is $-1<y<0$. Since $s\propto(e-e_0)^{\alpha/(\alpha+1)}$ near the
ground state, fit a regular function

$$
R(y)=\frac{[s(e)/s_\infty]^p}{(1+y)^q}.
$$

The default `"original"` uses $p=\alpha+1$ and $q=\alpha$ with
integer $\alpha$. The `"fractional"` option uses
$p=(\alpha+1)/\alpha$ and $q=1$ for any positive $\alpha$.
They coincide for $\alpha=1$. Supply the per-spin **log partition**
series to each constructor.

```python
e0 = -1 / math.pi
alpha = 1
auxiliary = glc.entropy_regularizer(ell, e0, alpha)
fit = glc.entropy_pade(ell, e0, alpha, 4, 4)
point = fit.evaluate_energy(-0.2)
print(auxiliary.order, auxiliary.coefficients[:2])
print(point.temperature, point.heat_capacity)
print(fit.low_temperature_amplitude(), math.pi / 3)
```

This $[4/4]$ fit uses terms through order 8 of the available 12.
At energy $-0.2$ it gives $T\simeq0.511353$ and $c\simeq0.258329$.
The point also carries `energy`, `entropy` and `free_energy`.
Inspect `fit.regularizer.poles` and `fit.regularizer.zeros` on the
physical interval.

### Compare at fixed temperature

`evaluate_energy` takes an **energy**. To compare with a direct
calculation at $\beta=4$, invert the returned temperature. On a
branch with positive heat capacity, temperature increases monotonically
with energy. The following bisection assumes this branch spans the
target temperature. Check the final temperature explicitly.

```python
def at_beta(fit, beta):
    # Bisect in energy using ds/de = beta on a single physical branch.
    lo, hi = fit.ground_energy, fit.infinite_temperature_energy
    if not (math.isfinite(beta) and beta > 0):
        raise ValueError("expected positive finite beta")
    for _ in range(50):
        mid = (lo + hi) / 2
        row = fit.evaluate_energy(mid)
        if 1 / row.temperature > beta:
            lo = mid
        else:
            hi = mid
    return row

predicted = at_beta(fit, 4)
print(predicted.temperature, predicted.heat_capacity, exact_heat(4))
```

The fit gives $c\simeq0.306296$ at $T=1/4$. The low-temperature
amplitude provides a more sensitive check of the endpoint.

```python
continuations = []
for degree in (2, 3, 4, 5, 6):
    trial = glc.entropy_pade(ell, e0, alpha, degree, degree)
    row = at_beta(trial, 4)
    continuations.append((degree, row.heat_capacity, trial.low_temperature_amplitude()))
print(continuations)
```

| Degrees | Highest input power | $c(T=1/4)$ | Predicted $A$ |
|---|---:|---:|---:|
| [2/2] | 4 | 0.281152 | 1.193607 |
| [3/3] | 6 | 0.302663 | 1.077422 |
| [4/4] | 8 | 0.306296 | 1.045617 |
| [5/5] | 10 | 0.306730 | 1.029775 |
| [6/6] | 12 | 0.306623 | 1.025609 |
| Free fermions | — | 0.307308 | 1.047198 |

The last two fits agree closely at $T=1/4$, while the eighth-order
fit happens to predict the endpoint amplitude more accurately. Check
the quantity you intend to use. An endpoint check alone cannot
certify the entire curve. A pole, a negative heat capacity or a loss
of entropy concavity warrants inspecting the fit and the assumed
inputs. This construction excludes activated thermodynamics and a
nonzero residual entropy.

Next, [examine Padé poles and differential approximants](extrapolation.md).
