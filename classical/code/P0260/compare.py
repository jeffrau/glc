"""Compare with Butera and Comi, Phys. Rev. B 72, 014442 (2005), Table II.

The table lists the coefficients of Kⁿ on the body-centred cubic lattice at g0 = 1.85 in
    χ_2 = Σ_r <φ_0 φ_r>_c,  Eq. (3),    χ_4 = Σ <φ_0 φ_i φ_j φ_k>_c,    μ_2 = Σ_r r² <φ_0 φ_r>_c.
Neighbours are at distance one, as the volume per site v = 4/(3√3) given below Eq. (7) shows.
The table has 21 or 22 digits. The last two to four differ from the values here, already in the
average <φ²> of a free site, which is χ_2 at n = 0.

Let M_k be the average of φ²ᵏ on a free site. Every coefficient is a sum of products M_k M_l ... with
rational factors that do not depend on V. A bond brings two powers of φ and each of the 2j fields
brings one, so k + l + ... = n + j. The three steps are
    1. split GLC's coefficients into powers of s = Kt, for the weight exp(s z²ᵃ) on -1 < z < 1,
    2. find the rational factors. Every a and every power of s gives one linear equation,
    3. insert the averages M_k for the paper's weight exp(-V).
Steps 1 and 2 are exact. Most have more equations than unknowns, and `solve` stops if one fails.
"""
import csv
import json
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import cache
from itertools import permutations
from math import factorial, prod

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def solve(equations):
    """Exact solution of linear equations, each a list of coefficients and then the right-hand side."""
    reduced = {}  # The equation with a leading 1 in each column.
    for row in equations:
        for k in range(len(row) - 1):
            if row[k] and k in reduced:
                row = [x - row[k]*y for x, y in zip(row, reduced[k])]
            elif row[k]:
                reduced[k] = [x/row[k] for x in row]
                break
        else:
            assert row[-1] == 0, "the equations contradict each other"
    solution = [0]*(len(equations[0]) - 1)
    for k in reversed(range(len(solution))):
        solution[k] = reduced[k][-1] - sum(x*y for x, y in zip(reduced[k], solution))
    return solution

# Step 1. The coefficient of Kᴺ is a polynomial in t. Its tʳ term has n = N - r bonds.
known = {}  # known[quantity][a][n, r]
def split(quantity, a, series, N, powers):
    """Find the coefficients of tʳ in the Kᴺ term. series is {t: coefficients of all orders}."""
    equations = [[Fraction(t)**r for r in powers] + [Fraction(c[N])] for t, c in series.items()]
    for r, c in zip(powers, solve(equations)):
        known.setdefault(quantity, {}).setdefault(a, {})[N - r, r] = c

for run in result["derivatives"]:
    for quantity in ("chi2", "chi4"):
        for N in range(len(run[quantity]["0"])):
            split(quantity, run["a"], run[quantity], N, range(N + 1))

# With r = (x, y, d) and x <= y <= d, <z_0 z_r> needs at least d bonds, and n - d is even.
for run in result["pairs"]:
    r = tuple(run["r"])
    d = r[-1]
    for N in range(d, len(run["zz"]["1"])):
        split(r, run["a"], run["zz"], N, range(N - d, -1, -2))

# Step 2. Averages for the weight exp(s z²ᵃ), as power series in s:
# M_k = ∫ z²ᵏ exp(s z²ᵃ) dz / ∫ exp(s z²ᵃ) dz.
terms = 20

def multiply(f, g):
    return [sum(f[i]*g[r-i] for i in range(r + 1)) for r in range(terms)]

@cache
def average(a, k):
    f, g = ([Fraction(1, (2*p + 2*a*r + 1)*factorial(r)) for r in range(terms)] for p in (k, 0))
    ratio = []
    for r in range(terms):
        ratio.append((f[r] - sum(ratio[i]*g[r-i] for i in range(r))) / g[0])
    return ratio

@cache
def average_product(a, product):
    """M_k1 M_k2 ... for product = (k1, k2, ...)."""
    if not product:
        return [1] + [0]*(terms - 1)
    return multiply(average(a, product[0]), average_product(a, product[1:]))

def products(total, largest):
    """All (k1, k2, ...) with k1 >= k2 >= ... and the given sum."""
    if not total:
        yield ()
    for k in range(min(total, largest), 0, -1):
        for rest in products(total - k, k):
            yield (k, *rest)

def polynomial(quantity, n, candidates):
    """{product of averages: rational factor} in the coefficient of Kⁿ."""
    equations = [[average_product(a, p)[r] for p in candidates] + [c]
                 for a, values in known[quantity].items()
                 for (bonds, r), c in values.items() if bonds == n]
    return dict(zip(candidates, solve(equations)))

# In χ_2j one site has at most n ends of bonds and 2j fields, so k <= n/2 + j.
# These are the last orders at which GLC's results fix all the factors.
chi = {}
for j, last in [(1, 10), (2, 9)]:
    for n in range(last + 1):
        chi[f"chi{2*j}", n] = polynomial(f"chi{2*j}", n, list(products(n + j, n//2 + j)))

# In <φ_0 φ_r> a path of d bonds joins the two sites. It visits d + 1 sites and gives each of them two
# powers of φ, counting the fields at its ends. The other n - d bonds may all end on one site.
pairs = {}
for r in known:
    if isinstance(r, tuple):
        d = r[-1]
        for n in range(d, 6, 2):
            pairs[r, n] = polynomial(r, n, [p for p in products(n + 1, 1 + (n - d)//2) if len(p) > d])

# Step 3. Averages M_k for the paper's weight, to more digits than the table has.
getcontext().prec = 64

def field_averages(g0, step):
    """Midpoint rule for 0 < φ < 4. Beyond that the weight is less than 10⁻¹⁰⁰."""
    phi2 = [((i + Decimal("0.5"))*step)**2 for i in range(int(4/step))]
    weight = [(-u - g0*(u - 1)**2).exp() for u in phi2]
    return [sum(w * u**k for w, u in zip(weight, phi2)) / sum(weight) for k in range(8)]

g0, step = Decimal("1.85"), 1/Decimal(128)
M = field_averages(g0, step)
error = max(abs(x - y) for x, y in zip(M, field_averages(g0, 2*step)))
print(f"error of the integrals: {error:.0e}")

def coefficients(M):
    """{(observable, n): coefficient of Kⁿ}, for given averages M_k."""
    def evaluate(polynomial):
        return sum(Decimal(c.numerator)/c.denominator * prod(M[k] for k in p) for p, c in polynomial.items())
    values = {key: evaluate(p) for key, p in chi.items()}
    for n in range(6):
        # Sum over r. Symmetry gives every sign and permutation of (x, y, d) the same <φ_0 φ_r>.
        # A nearest neighbour (1, 1, 1) is at distance one, so r² = (x² + y² + d²)/3.
        values["m2", n] = sum(
            2**sum(x > 0 for x in r) * len(set(permutations(r))) * Decimal(sum(x*x for x in r))/3 * evaluate(p)
            for (r, bonds), p in pairs.items() if bonds == n)
    return {key: Fraction(round(Decimal(value), 32)) for key, value in values.items()}

values = coefficients(M)
for row in reference:
    calculated = values[row["observable"], int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
relative = max(abs(row["residual"]/float(row["source"])) for row in reference if float(row["source"]))
print(f"largest relative difference: {relative:.1e}")

# Can small errors of the averages in the paper explain the differences? These shifts of <φ²>, <φ⁴> and
# <φ⁶> were chosen to fit the table. They are used for this test only.
shifted = list(M)
for k, shift in [(1, "2.637e-20"), (2, "2.015e-20"), (3, "2.401e-20")]:
    shifted[k] *= 1 - Decimal(shift)
values = coefficients(shifted)
agree = 0
for row in reference:
    residual = values[row["observable"], int(row["power"])] - Fraction(row["source"])
    agree += abs(residual) <= Fraction(row["tolerance"])
print(f"with the averages lowered by 2.637, 2.015 and 2.401 parts in 10²⁰: {agree} of {len(reference)} agree")
