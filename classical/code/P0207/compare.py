"""Compare with Oitmaa, J. Phys. A 14, 1159 (1981), Table 1.

With v1 = tanh K1 and v2 = tanh K2, the paper prints a_mn, c^F_mn and c^SAF_mn in
    (1/N) ln Z = ln 2 + 2 ln cosh K1 + 2 ln cosh K2 + Σ a_mn v1^m v2^n,                (4)
    χ_F = Σ_j <σ_0 σ_j> = 1 + 2 Σ c^F_mn v1^m v2^n,                                   (5)
    χ_SAF = Σ_j (-1)^x_j <σ_0 σ_j> = 1 + 2 Σ c^SAF_mn v1^m v2^n.                   (6), (7)
In reference.csv the power is m, and each model is one value of n.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def in_v(a):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(a))]
    return total

def polynomial(y):
    """Coefficients of the polynomial with the values y[0], y[1], ... at 0, 1, ..."""
    y = list(y)
    for k in range(1, len(y)):  # Newton's divided differences
        for i in reversed(range(k, len(y))):
            y[i] = (y[i] - y[i-1])/k
    p = []
    for k in reversed(range(len(y))):  # Multiply by (r - k) and add y[k].
        p = [a - k*b for a, b in zip([0] + p, p + [0])]
        p[0] += y[k]
    return p

def in_v1_v2(samples):
    """The terms {(m, n): coefficient of v1^m v2^n} from series in 1/T at J2/J1 = 0, 1, 2, ..."""
    samples = [[Fraction(c) for c in row] for row in samples]
    size = len(samples[0])
    table = [[Fraction(0)]*size for _ in range(size)]
    for degree in range(size):
        for n, c in enumerate(polynomial([samples[r][degree] for r in range(degree+1)])):
            table[degree-n][n] = c  # K1^(degree-n) K2^n
    for _ in range(2):  # First K2 to v2 in each row, then K1 to v1 in each column.
        table = [list(column) for column in zip(*[in_v(row) for row in table])]
    return {(m, n): table[m][n] for m in range(size) for n in range(size-m)}

a = in_v1_v2(result["ln Z"])
for n in range(2, 12, 2):  # 2 ln cosh K = 2 (v²/2 + v⁴/4 + v⁶/6 + ...)
    a[n, 0] -= Fraction(2, n)
    a[0, n] -= Fraction(2, n)
c_F = {mn: c/2 for mn, c in in_v1_v2(result["T chi_F"]).items()}
c_SAF = {mn: c/2 for mn, c in in_v1_v2(result["T chi_SAF"]).items()}

# Some higher terms follow from the correlations g(x, y) on a square lattice with one coupling v.
# With J1 = 0 the lattice splits into two of these, one for each colour of a chessboard.
g = {(x, y): in_v([Fraction(c) for c in series]) for (x, y, _), series in result["correlations"]}
chi = [sum(series[n] for series in g.values()) for n in range(12)]
stripe = [sum((-1)**abs(x) * series[n] for (x, y), series in g.items()) for n in range(12)]
more_a, more_F, more_SAF = {}, {}, {}

# One coupling. There are two bonds per site, so d(ln Z)/dK = 2 g(1, 0). Eq. (4) takes out
# 2 ln cosh K, with derivative 2v. As dv/dK = 1 - v², Σ n a_n0 v^(n-1) = 2 (g(1, 0) - v)/(1 - v²).
for n in range(2, 13, 2):
    more_a[n, 0] = more_a[0, n] = Fraction(2, n)*(sum(g[1, 0][1:n:2]) - 1)
# Each diagonal bond changes x by one, which gives the sign (-1)^n in χ_SAF.
for n in range(1, 12):
    more_F[n, 0] = more_F[0, n] = chi[n]/2
    more_SAF[n, 0] = stripe[n]/2
    more_SAF[0, n] = (-1)**n * chi[n]/2

# First order in v1. One bond joins the two halves, and each site has four, so χ_F = 4 χ(v2)² v1.
for n, c in enumerate(times(chi, chi)[:11]):
    more_F[1, n] = 4*c/2

# Second order in v1. Two bonds join the halves, with one end of each on either half. If the ends
# on one half are (x, y) apart, in units of the diagonal bonds, the others are (x, y), (x+1, y),
# (x, y+1) or (x+1, y+1) apart. There are two bonds per site, and each pair is counted twice.
pairs = [0]*12
for (x, y), series in g.items():
    for other in ((x, y), (x+1, y), (x, y+1), (x+1, y+1)):
        if other in g:
            pairs = [p + q for p, q in zip(pairs, times(series, g[other]))]
for n in range(1, 11):  # At n = 0 the two bonds are the same one.
    more_a[2, n] = pairs[n]

# Both routes give the same coefficients where they overlap.
for table, more in ((a, more_a), (c_F, more_F), (c_SAF, more_SAF)):
    assert all(table[mn] == c for mn, c in more.items() if mn in table)
    table.update(more)

# The models m134m0, m134m1, ... in reference.csv are the powers n of v2 in this order.
columns = ([(a, n) for n in [*range(11), 12]] + [(c_F, n) for n in range(12)]
           + [(c_SAF, n) for n in range(12)])
series = {f"m134m{i}": column for i, column in enumerate(columns)}

for row in reference:
    table, n = series[row["model"]]
    calculated = table[int(row["power"]), n]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
