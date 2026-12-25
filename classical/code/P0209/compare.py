"""Compare with Oitmaa, J. Phys. A 15, 573 (1982), Table 1.

With v1 = tanh K1 and v2 = tanh K2, the paper prints a_mn, c^F_mn and c^P_mn in
    (1/N) ln Z = ln 2 + 3 ln cosh K1 + 3 ln cosh K2 + Σ a_mn v1^m v2^n,                (4)
    χ_F = Σ_j <σ_0 σ_j> = 1 + 2 Σ c^F_mn v1^m v2^n,                                   (5)
    χ_P = Σ_j λ_j <σ_0 σ_j> = 1 + 2 Σ c^P_mn v1^m v2^n,                               (6)
where λ = 1 on the sublattice of site 0 and -1/2 on the other two.
In reference.csv the power is m, and each model is one value of n.

Seven values of c^P_m0 disagree. They are half-integers printed as the integer nearer to zero.
At m = 1 this can be seen without a calculation. All six neighbours have λ = -1/2, so
2 c^P_10 = -3, but the table has c^P_10 = -1.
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
for n in range(2, 10, 2):  # 3 ln cosh K = 3 (v²/2 + v⁴/4 + v⁶/6 + ...)
    a[n, 0] -= Fraction(3, n)
    a[0, n] -= Fraction(3, n)
c_F = {mn: c/2 for mn, c in in_v1_v2(result["T chi_F"]).items()}

# Let S be Σ_j <σ_0 σ_j> over the sublattice of site 0 and S' the same over either of the others.
# Then χ_P = S - S'. The fields 1, -1 and 0 give (2/3) (S - S') per site.
c_P = {mn: Fraction(3, 2)*c/2 for mn, c in in_v1_v2(result["T chi_three"]).items()}

# Some higher terms follow from the correlations g(x, y) on a triangular lattice with one coupling
# v. With J1 = 0 the lattice splits into three of these, which are the sublattices.
# The separations are x (1, 0) + y (1/2, √3/2), on the sublattice of site 0 if x - y is 0 mod 3.
g = {(x, y): in_v([Fraction(c) for c in series]) for (x, y, _), series in result["correlations"]}
chi = [sum(series[n] for series in g.values()) for n in range(11)]
potts = [sum(series[n] * (Fraction(-1, 2) if (x - y) % 3 else 1) for (x, y), series in g.items())
         for n in range(11)]
more_a, more_F, more_P = {}, {}, {}

# One coupling. There are three bonds per site, so d(ln Z)/dK = 3 g(1, 0). Eq. (4) takes out
# 3 ln cosh K, with derivative 3v. As dv/dK = 1 - v², Σ n a_n0 v^(n-1) = 3 (g(1, 0) - v)/(1 - v²).
nearest = list(g[1, 0])
nearest[1] -= 1
for n in range(2, 12):
    more_a[n, 0] = more_a[0, n] = Fraction(3, n)*sum(nearest[n-1::-2])
for n in range(1, 11):
    more_F[n, 0] = more_F[0, n] = chi[n]/2
    more_P[n, 0] = potts[n]/2
    more_P[0, n] = chi[n]/2  # The bonds J2 stay on one sublattice, where λ = 1.

# First order in v2. Each of the three second-neighbour bonds per site gives g(1, 1).
for m in range(1, 11):
    more_a[m, 1] = 3*g[1, 1][m]

# First order in v1. One bond joins two sublattices, and each site has six, so χ_F = 6 χ(v2)² v1.
# The far end always has λ = -1/2.
for n, c in enumerate(times(chi, chi)[:10]):
    more_F[1, n] = 6*c/2
    more_P[1, n] = -3*c/2

# Second order in v1. Two bonds join the same two sublattices. If their ends on one of these are
# (x, y) apart, in units of the bonds J2, the ends on the other are (x, y), (x+1, y) or (x, y+1)
# apart. There are three bonds per site, and each pair is counted twice.
pairs = [0]*11
for (x, y), series in g.items():
    for other in ((x, y), (x+1, y), (x, y+1)):
        if other in g:
            pairs = [p + q for p, q in zip(pairs, times(series, g[other]))]
for n in range(1, 10):  # At n = 0 the two bonds are the same one.
    more_a[2, n] = Fraction(3, 2)*pairs[n]

# Both routes give the same coefficients where they overlap.
for table, more in ((a, more_a), (c_F, more_F), (c_P, more_P)):
    assert all(table[mn] == c for mn, c in more.items() if mn in table)
    table.update(more)

# The models m141m0, m141m1, ... in reference.csv are the powers n of v2 in this order.
columns = ([(a, n) for n in range(12)] + [(c_F, n) for n in range(11)]
           + [(c_P, n) for n in range(11)])
series = {f"m141m{i}": column for i, column in enumerate(columns)}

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
