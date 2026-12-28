# Extrapolation and singularities

[Python guide](../python-interface.md) · [Accuracy](accuracy.md) · [Planning a run](performance.md)

There are two different uses of a pole. If you want the heat capacity
at a regular point, a pole between the origin and that point can make
a fit unusable. If you want to locate a critical point, a pole of the
logarithmic derivative may be the signal. The examples below show how
to tell what the Python interface has actually found.

![Taylor and Padé heat capacities compared with the exact XX result, and absolute errors of two continuations](figures/xx-continuation.png)

*Left, the twelfth-order Taylor series and the $[6/6]$ Padé for the XX
chain. The dotted line marks a real pole. Right, absolute errors of
the $[6/4]$ Padé and a first-order integrated differential approximant
with degrees $(4,3,3)$. The dots mark $\beta J=4$.*

## Extrapolate a thermal series

Start a fresh session. We use the [spin-half XX chain](accuracy.md#the-xx-chain)
with unit exchange, no field and one spin per cell. The exact heat
capacity per spin at $\beta=4$ is approximately 0.30730776 in units
of $k_B$.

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
hot.save("xx-thermal.json")
print(heat(4))    # -57.597037...
```

The [figure script](figures/plot_xx.py) uses this saved result and
the [free-fermion integral](accuracy.md#an-independent-thermodynamic-check).
With Matplotlib installed, run `python docs/python/figures/plot_xx.py`
from the repository root with `xx-thermal.json` there. It writes
`xx-continuation.png`.

### Fit one rational function

A $[m/n]$ Padé matches the input through power $m+n$ with
$P_m(x)/Q_n(x)$, where $Q_n(0)=1$. The module functions accept a
`Series` or a sequence in increasing power. For a `Series` named `s`,
`s.pade(m, n)` and `glc.pade(s, m, n)` are equivalent. The same
convention applies to the other fit and table methods on this page.

```text
glc.pade(coefficients, numerator_order, denominator_order)
glc.dlog_pade(coefficients, numerator_order, denominator_order)
glc.pade_table(coefficients, *, at=None, max_degree=6, dlog=False)
glc.pade_residue(fit, pole)
```

```python
p64 = heat.pade(6, 4)
p66 = heat.pade(6, 6)
print(p64.numerator, p64.denominator)
print(p64.poles)
print(p64.evaluate(4), p66.evaluate(4))
obstruction = p66.select_pole(positive=True)
print(obstruction.position, obstruction.residue)
```

The $[6/4]$ fit uses powers through 10. Its poles are imaginary and
it gives 0.306486. The $[6/6]$ fit uses all 12 powers. Its value at
4 is finite, but there is a pole at **3.861068**. The XX chain has
no positive-temperature divergence. The right branch of that fit
is unsuitable for extrapolating from $\beta=0$ to 4.

### Screen a table before quoting a value

```python
table = heat.pade_table(at=4, max_degree=6)
rows = {(row["m"], row["n"]): row for row in table["approximants"]}
for degrees in ((3, 3), (4, 4), (6, 4), (4, 6), (6, 6)):
    row = rows[degrees]
    if row["status"] == "rejected":
        print(degrees, row["reason"])
    else:
        print(degrees, row["value"], row["eligible"])
print(rows[6, 6]["pole_between_origin_and_evaluation"])  # True
```

| Degrees | Last input power | Value at 4 | Decision |
|---|---:|---:|---|
| [3/3] | 6 | — | Nonunique or defective fit |
| [4/4] | 8 | 0.304000 | Eligible |
| [6/4] | 10 | 0.306486 | Eligible |
| [4/6] | 10 | 0.306028 | Eligible |
| [6/6] | 12 | 0.270338 | Intervening pole |

An even series supplies many zero equations. Some choices of degrees
are singular, and others may return the same fit at successive orders.
Keep the rejected rows when assessing the evidence for a result.

- The table considers $0\le m\le$ `max_degree` and
  $1\le n\le$ `max_degree` with $|m-n|\le2$ and enough coefficients.
  The degree cap can be 1 through 64. A `"fit"` row contains polynomials,
  poles, zeros and a reciprocal condition estimate for the scaled linear solve.
- Supply `at` to request `value` and `eligible`. The eligibility test
  screens intervening real poles, nearby pole-zero cancellations, very
  ill-conditioned fits and nonfinite values. A rejected fit has a
  `reason`. Only read keys belonging to that status.
- `eligible_value_range`, when present, spans the eligible values
  across **all** included degrees. For a comparison at a particular
  order, filter the rows by degree sum first. The fits share input
  coefficients. Their spread has no statistical confidence level.

### Series units

GLC scales the fitting variable
for each Padé, Dlog Padé and integrated differential approximant. If you
replace $c_k$ by $J^k c_k$ for positive $J$, divide the evaluation point,
pole positions and interval bounds by $J$ for the same physical comparison.
GLC tries multiple scales when the rate of coefficient growth changes.
A small nonzero constant stays in the Padé or differential fit.
The returned polynomials use the input units. The reported
`reciprocal_condition` refers to the scaled system.

## Integrated differential approximants

Fit a first-order equation for $f$ and integrate it from the known
value at zero,

$$
P(x) f'(x)+Q(x) f(x)=R(x),\qquad P(0)=1.
$$

A simple zero of $P$ can describe a noninteger power singularity.
The returned `singularities` are the roots of $P$. A zero can be
removable for a particular solution. A real one on the integration
path still causes rejection.

```text
glc.differential_approximant(coefficients, p_order, q_order, r_order)
glc.ida_table(coefficients, *, at=1.0, max_degree=3)
```

```python
ida = heat.differential_approximant(4, 3, 3)
estimate = ida.evaluate(4, relative_tolerance=1e-10, absolute_tolerance=1e-12)
tighter = ida.evaluate(4, relative_tolerance=1e-12, absolute_tolerance=1e-14)
print(estimate, tighter)
print(ida.singularities)
id_rows = heat.ida_table(at=4, max_degree=4)["approximants"]
for row in id_rows:
    degrees = (row["p_degree"], row["q_degree"], row["r_degree"])
    print(degrees, row["status"], row.get("value", row.get("reason")))
```

This gives $0.30707432$ at $\beta=4$, about $2.33\times10^{-4}$
below the exact result. Tightening the integration tolerances changes
the value by less than $10^{-10}$. That tests the integration of
this particular equation. To test the continuation, change the degrees
or the number of input powers.

A single fit of degrees $(p,q,r)$ needs at least $p+q+r+3$
coefficients. Its `p`, `q` and `r` arrays give the polynomials in
ascending power. Inspect `initial` and `reciprocal_condition` as well.
The table uses $p+q+r=N-2$ for known order $N$, with $p\ge1$,
degree differences at most two and a cap from 1 to 12.
At order 12 the default cap of 3 gives **no rows**. With a cap of 4
only one of six triples succeeds in this example.

```python
accepted = {}
for n in (8, 10, 12):
    trial = heat.truncate(n).ida_table(at=4, max_degree=4)
    accepted[n] = [row["value"] for row in trial["approximants"]
                   if row["status"] == "accepted"]
    print(n, accepted[n])
```

The two accepted eighth-order estimates are about 0.27819 and
0.30676. At orders ten and twelve the single accepted values are
0.30741 and 0.30707. Report how few fits survived. Direct evaluation
raises an exception on integration failure or a result outside the
representable range. A table records a rejection with a reason.
Changing a tolerance cannot restore a missing series coefficient.

## Locate a zero with Dlog Padé

For a power law $f(x)\sim A(x_c-x)^p$,

$$
\frac{f'(x)}{f(x)}\sim\frac{p}{x-x_c}.
$$

The signed residue is positive for a closing gap with $p=\nu$,
and negative for a divergence with $p=-\gamma$. The same test
applies to a vanishing order parameter. The fitted Dlog function
returns $f'/f$ when evaluated.

Take the ferromagnetic Ising chain with
$H=-2\sum_j S_j^z S_{j+1}^z-\lambda\sum_j S_j^x$.
The reference selects the positive branch of the longitudinal
magnetization. Keep the tenth-order series per spin.

```python
magnet = glc.model(field=[1, 0, 0])
a = magnet.add_spin(0.5)
magnet.add_exchange(a, a, [1], [[0, 0, 0], [0, 0, 0], [0, 0, -2]])
ordered = glc.ising(magnet, axes={a: [0, 0, 1]}, order=10, algorithm="sites")
ordered.add_observable("m", glc.spin("z"))
moment = ordered.run(threads=1).expectation("m")
print(moment.coefficients[:5])
dlog = moment.dlog_pade(1, 2)
closure = dlog.select_pole(positive=True)
print(dlog.numerator, dlog.denominator)
print(closure.position, closure.residue)
analysis = moment.pade_analysis(dlog=True, positive=True, max_degree=5)
summary = analysis.consensus
print(summary.status)
if summary.status == "stable":
    for row in summary.by_order:
        print(row.order, row.fits, row.position, row.residue)
```

The first terms are $1/2-\lambda^2/16-7\lambda^4/256$.
The $[1/2]$ logarithmic derivative is especially simple,

$$
\frac{m'}{m}\simeq-\frac{\lambda}{4(1-\lambda^2)}.
$$

There are two poles at $\pm1$. Restricting to positive coupling
gives $\lambda_c=1$ with residue $1/8$. Integrating this fitted
derivative gives a candidate function $m(0)(1-\lambda^2)^{1/8}$.
Check its predictions against all the coefficients, including those
unused in the low-degree fit.

```python
model_series = glc.Series([1, 0, -1] + [0]*8, variable="lambda")
prediction = 0.5 * model_series.power(1/8)
print((prediction - moment).coefficients)
```

These zeros at higher powers of `model_series` specify the polynomial
inside the candidate function. No zeros are appended to the measured
series. Agreement through power ten checks the continuation against
the held-out terms. It cannot uniquely determine the function beyond
the known order.

### Leading powers and residues

If $f=x^k g$ with $g(0)\ne0$, then $f'/f=k/x+g'/g$.
A Dlog fit of degrees $m,n$ needs the **original** series through
power $m+n+k+1$. GLC records `origin_power=k` separately. This term
is included in evaluation and excluded from the list of additional
poles.

```python
heat_log = heat.dlog_pade(1, 2)
print(heat_log.origin_power, glc.pade_residue(heat_log, 0))   # 2, 2+0j
print(glc.pade_residue(dlog, closure.position))              # 0.125+0j
```

Dlog divides by the first nonzero coefficient. GLC raises an error if
that term is negligible at the scale set by later terms. The check compares
its magnitude with double precision epsilon relative to the dominant term
at the second edge of the upper convex hull of $(k,\log |c_k|)$.
Each edge joins two nonzero coefficients and sets a scale at which
their terms have equal magnitude. The check requires at least two nonzero terms beyond the first edge, so a single
tiny final coefficient cannot trigger it. A table uses the prefix for its
largest requested degrees. Check the indicated order against the physics
of the series. Set it to exactly zero only if it is roundoff. If the term
is physical, ordinary Padé and integrated differential approximants retain it.

For a simple pole $z$ of $P/Q$, `pade_residue` returns the complex
number $P(z)/Q'(z)$. It also accepts a `pade_table` row and a pole
encoded as `[real, imaginary]`. Treat a complex pair as a pair.
Taking only its real part would introduce a real singularity by hand.

## When two positive poles survive

Use an algebraic control with known poles,
$f(x)=1/(1/2-x)-1/(1-x)$. Its coefficients are $2^{j+1}-1$.
The two positive poles have opposite signed residues.

```python
series = glc.Series([2**(j + 1) - 1 for j in range(9)])
candidate = series.pade(3, 2)
unrestricted = candidate.select_pole(positive=True)
print(unrestricted.status, unrestricted.position)
for p in unrestricted.candidates:
    print(p.position, p.residue)

signed = candidate.select_pole(positive=True, residue_sign=-1)
print(signed.status, signed.position, signed.residue)
branches = series.pade_analysis(max_degree=4, min_order=4, positive=True)
print(branches.consensus.status)
```

The first status is `ambiguous` and the position is `None`.
For a specified **positive divergence approached from the left**,
a simple pole of $f$ must have negative residue. That additional
assumption selects $1/2$ with residue $-1$. Without the assumption
the cross-fit analysis also reports ambiguity.

### Near cancellation

The following rational function has two genuine poles. One carries
a deliberately tiny residue and lies close to a numerator zero.
This tests how a numerical filter can also exclude a weak physical
feature.

```python
weak = glc.Series([0.6 / 0.625**(k+1) - 1.4e-7 / 0.125**(k+1)
                   for k in range(9)])
doublet = weak.pade(3, 2)
diagnostics = sorted(doublet.pole_diagnostics(), key=lambda d: d.position.real)
for d in diagnostics:
    print(d.position, d.nearest_zero, d.relative_separation, d.flags)
print(doublet.select_pole(positive=True).status)
print(doublet.select_pole(positive=True, exclude_defective=False).status)
```

The pole at 0.125 has residue $1.4\times10^{-7}$ and relative
separation from the nearest zero about $4.67\times10^{-7}$. With
the default threshold it is flagged `near_cancellation`. The pole
at 0.625 remains available. Disabling the filter restores ambiguity.
The raw `poles` and `zeros` are unchanged. A small residue alone
is advisory. Compare the pole and the nearby zero across orders
before assigning a physical singularity.

## Compare degrees and orders

```text
glc.pade_analysis(coefficients, *, dlog=False, max_degree=6, min_order=0, positive=False, interval=None, residue_sign=0, exclude_defective=True, min_fits=3, min_orders=2, match_tolerance=0.03, x_scale=None, f_scale=None, real_tolerance=1e-09, cancellation_tolerance=1e-06, residue_tolerance=1e-06)
```

`pole_diagnostics` annotates every root of one fit. `select_pole`
asks whether exactly one survives. `pade_analysis` groups recurring
positions across different fits. Keep these decisions separate.

| Object | Fields to inspect |
|---|---|
| Single pole | `position`, `residue`, `nearest_zero`, `relative_separation`, `condition`, `flags` and exclusion `reasons` |
| Single selection | `status`, `candidates` and `rejected`. Only `selected` has a unique position. |
| Analysis | `approximants` for failed fits, `poles` for all roots, `rejected` for exclusions and `branches` for recurring positions |
| Consensus | `status`, `by_order`, `fits`, `position`, `spread`, `residue` and `residue_spread` when stable |

By default a stable branch needs three fits at two or more distinct
input orders, with support at the highest successful order. A higher
degree can be rank deficient when the function is already described
by a lower-degree fit, as in the Ising example. Check the actual
orders in `by_order`. The available input order and the highest
successful fit order can differ.

Stability uses positions. Check the residue history independently
before reporting an exponent. Vary `match_tolerance` for closely
spaced branches. `ambiguous` means several stable branches survived,
`insufficient` means candidates lacked enough support, and
`no_candidate` means none survived. A defensible conclusion can be
that the series does not distinguish the alternatives.

Next, [measure symmetry reductions and plan a larger calculation](performance.md).

## Euler and Wynn transformations

Use these methods when you have a sequence of successive estimates.
The input to Wynn is a list of partial sums. Euler takes the signed
increments. The raw functions number the first entry zero.

```text
glc.wynn(*, partial_sums, cycles=1, parity=None)
glc.wynn_table(*, partial_sums, cycles=None, parity=None)
glc.euler(*, increments, start, parity=None)
glc.euler_table(*, increments, start=None, parity=None)
```

```python
import glc

# Alternating unit increments give the partial sums 1, 0, 1, 0, ...
terms = [1, -1, 1, -1, 1, -1, 1]
assert glc.euler(increments=terms, start=0) == .5
assert glc.wynn(partial_sums=[1, 0, 1, 0, 1, 0, 1]) == .5
alternating = glc.Series(terms)
assert alternating.euler(at=1, start=4) == .5
assert alternating.wynn(at=1) == .5
print(alternating.wynn_table(at=1)["approximants"][-1])
```

For `Series` and `ComplexSeries`, the increment is $a_n x^n$ at the chosen
`at=x`. These numerical transforms use Python float or complex arithmetic.
Use `to_numeric()` first on an exact series. A complex Wynn calculation
retains the full complex numbers in the reciprocal differences.

**Euler.** Choose an inclusive tail start $p$ after inspecting the signs.
Keep the prefix through $p-1$. The implementation averages adjacent
signed terms, adding half of the leading term at each step. Equivalently,
with bare partial sums $S_i$, final order $N$, $d=N-p+1$ and $S_{-1}=0$,
the estimate is

$$
2^{-d}\sum_{j=0}^d {d\choose j} S_{p-1+j}.
$$

For one tail term this gives $(S_{p-1}+S_p)/2$. No automatic sign
alternation is applied. Vary the start to see how much it matters.

**Wynn.** Each cycle removes two entries. A row ending at order $N$ after
$c$ cycles uses the last $2c+1$ successive partial sums up to $N$.
Initialize $\epsilon_{-1}^{(i)}=0$, $\epsilon_0^{(i)}=S_i$ and use

$$
\epsilon_{k+1}^{(i)}=\epsilon_{k-1}^{(i+1)}
+\frac{1}{\epsilon_k^{(i+1)}-\epsilon_k^{(i)}}.
$$

Only even columns $2c$ are estimates. A zero or unresolved difference
(at most 32 machine epsilons times the larger magnitude of the operands)
rejects dependent windows. A direct call raises for a rejected final
window. A table retains the reason, the input orders and the smallest
relative difference encountered. An eligible window can still be inaccurate.

Use `parity="even"` or `parity="odd"` to select **partial sums** by their
original labels before either transformation. Intervening increments still
contribute to those sums. A tail start must be a selected label. This can
resolve repeated sums from symmetry-forbidden powers without dropping
known zeros from the underlying series.

The table methods return `input_orders`, `transformed_orders` and one row
per estimate in `approximants`. Each row identifies the final `order`, its
input labels, parameters, `status`, `eligible` and `value`. Omitting `cycles`
or `start` in a table includes all feasible choices. Compare neighboring
orders and parameters. See [grid transformations](nlce.md#transform-a-saved-sequence)
for the same operations at multiple temperatures.
