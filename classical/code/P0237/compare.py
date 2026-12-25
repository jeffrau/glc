"""Compare with Campostrini et al., Phys. Rev. B 63, 214503 (2001), Tables XVII and XVIII.

The tables are for the φ⁴ model with λ = 2.07 ("phi207") and the dd-XY model with D = 1.02 ("ddxy").
They list the coefficients of βⁿ in m₂ = Σ_x x² <φ(0)φ(x)>, Eq. (B1), and in the connected 2j-point
functions summed over the lattice, Eq. (B2), χ₂ⱼ for j = 1 to 5 (χ₂ is the susceptibility χ).

The coefficient of βⁿ is a polynomial in the moments of the local weight,
    c_k = <φ²ᵏ>/(2ᵏ k!) at β = 0.
Each bond puts one φ on each of its two sites and the fields add 2j, or two for m₂. A term is
therefore a product c_k c_l ... with k + l + ... = n + j (n + 1 for m₂). A site meets a bond at most n
times, so no index exceeds n/2 + j.

Normalization. Eqs. (B1) and (B2) sum over both components of φ. The tables do so for χ₂ only. The other
columns are taken for one component. This is inferred from the tables: at n = 0 their χ₂ⱼ are the cumulants of
one component of a free φ, and at n = 1 their m₂ is half of χ₂ although all pairs are then at distance 1.

Three printed values, m₂ at β for φ⁴ and χ₄ at β⁵ and χ₁₀ at β for dd-XY, are off by 0.528 to 0.546 of the last
digit, just over the allowed half. Rounding first to one more digit and then rounding a final 5 down would
give this.
"""
import csv
import json
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import cache
from math import comb, factorial, prod

with open("result.json") as f:
    runs = {(run["a"], run["v"], run["t"]): run["chi"] for run in json.load(f)}
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def solve(matrix, values):
    """Exact solution of linear equations. There can be more equations than unknowns, and all must hold."""
    rows = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(matrix, values)]
    unknowns = len(matrix[0])
    for k in range(unknowns):
        pivot = next(i for i in range(k, len(rows)) if rows[i][k])
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [x/rows[k][k] for x in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[k]:
                rows[i] = [x - row[k]*y for x, y in zip(row, rows[k])]
    assert not any(row[-1] for row in rows[unknowns:])
    return [row[-1] for row in rows[:unknowns]]

@cache
def split(a, v, j, N):
    """Separate the bonds from the potential. The coefficient of βᴺ is Σ_r tʳ A(N - r, r), where A(n, r)
    has n bonds and r factors of z²ᵃ. Returns A(N - r, r) for r = 0 to N."""
    ts = range(N + 1)
    return solve([[t**r for r in range(N + 1)] for t in ts], [runs[a, v, t][str(2*j)][N] for t in ts])

# Moments of φ = (Sˣ, Sʸ) for a spin on the unit sphere with weight exp(s z²ᵃ), s = βt, as power series
# in s through s¹⁵. Here φ² = 1 - z² and z is uniform between -1 and 1, so
#     <φ²ᵏ z²ᵐ> = ∫₀¹ (1 - z²)ᵏ z²ᵐ dz = Σ_i (-1)ⁱ C(k, i)/(2m + 2i + 1).
def multiply(f, g):
    return [sum(f[i]*g[r-i] for i in range(r + 1)) for r in range(len(f))]

@cache
def sphere_moment(a, k):
    """The series c_k(s)."""
    def integral(k):
        return [sum(Fraction((-1)**i * comb(k, i), 2*a*r + 2*i + 1) for i in range(k + 1))/factorial(r)
                for r in range(16)]
    numerator, norm = integral(k), integral(0)
    c = []
    for r in range(16):
        c.append(numerator[r] - sum(c[r-i]*norm[i] for i in range(1, r + 1)))
    return [x/(2**k * factorial(k)) for x in c]

def partitions(total, largest):
    """All ways to write total as a sum of integers up to largest, in decreasing order."""
    if total == 0:
        return [()]
    return [(k, *rest) for k in range(1, min(total, largest) + 1) for rest in partitions(total - k, k)]

@cache
def polynomial(column, n):
    """Coefficient of βⁿ as {(k, l, ...): factor of c_k c_l ...}, for one component of φ."""
    j = 1 if column == "m2" else int(column.removeprefix("chi"))//2
    last = 8 if column == "m2" else 17 - 2*j  # last power of β in result.json
    terms = partitions(n + j, n//2 + j)
    matrix, values = [], []
    for a in range(1, 6):
        products = []
        for term in terms:
            series = [1] + [0]*15
            for k in term:
                series = multiply(series, sphere_moment(a, k))
            products.append(series)
        for r in range(last - n + 1):
            matrix.append([series[r] for series in products])
            if column == "m2":
                # The response at wavevector q is Σ_x C(x) cos(q x₁), a polynomial of degree n in
                # cos q. The derivative of cos(q x₁) with respect to cos q at q = 0 is x₁², and
                # the three axes are equivalent.
                cosines = [Fraction(1 - v*v, 1 + v*v) for v in range(6)]
                p = solve([[c**i for i in range(n + 1)] for c in cosines],
                          [split(a, v, 1, n + r)[r] for v in range(6)])
                values.append(3*sum(i*p[i] for i in range(n + 1)))
            else:
                values.append(split(a, 0, j, n + r)[r])
    return dict(zip(terms, solve(matrix, values)))

getcontext().prec = 64
pi = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")

# Moments <φ²ᵏ> of the φ⁴ weight. With u = φ² they are integrals of uᵏ exp(-u - λ(u-1)²) over u > 0, and
# up to a constant the exponent is -λ(u-b)² with b = 1 - 1/(2λ). Integration by parts gives
#     I₁ = b I₀ + exp(-λb²)/(2λ),  I_k = b I_(k-1) + (k-1) I_(k-2)/(2λ).
lam = Decimal("2.07")
b = 1 - 1/(2*lam)
# I₀ is half a Gaussian for u > b plus the integral from 0 to b, from the Taylor series of the exponential.
I = [(pi/lam).sqrt()/2 + sum(b*(-lam*b*b)**i/(factorial(i)*(2*i + 1)) for i in range(90))]
I.append(b*I[0] + (-lam*b*b).exp()/(2*lam))
for k in range(2, 9):
    I.append(b*I[k-1] + (k - 1)*I[k-2]/(2*lam))
phi4 = [x/I[0] for x in I]

# In the dd-XY model φ² is 1 with probability e^D/(1 + e^D) and otherwise 0, because the measure, Eq. (7),
# gives the point φ = 0 and the whole unit circle the same weight before the factor exp(Dφ²).
e_D = Decimal("1.02").exp()
ddxy = [1] + 8*[e_D/(1 + e_D)]

c = {name: [Fraction(x)/(2**k * factorial(k)) for k, x in enumerate(moments)]
     for name, moments in [("phi207", phi4), ("ddxy", ddxy)]}

for row in reference:
    components = 2 if row["observable"] == "chi2" else 1
    terms = polynomial(row["observable"], int(row["power"]))
    value = sum(p*prod(c[row["model"]][k] for k in term) for term, p in terms.items())
    # The moments have 64 digits. The result is kept to 32 decimals.
    calculated = round(components*value, 32)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
