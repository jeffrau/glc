"""Compare with Oitmaa and Velgakis, J. Phys. A 20, 1495 (1987), Tables 1, 2(a), 3(a) and 4.

With v = tanh K and w = tanh K', Tables 1 and 4 list C_ns and a_ns in
    χ(0) = 1 + Σ C_ns v^(n-s) w^s                                       (3)
    ln Z = ln 2 + 2 ln cosh K + 2 ln cosh K' + Σ a_ns v^(n-s) w^s.      (5)
Table 2(a) gives χ(0) for J' = -0.3 J, in powers of K and of K" = K/(1 + 2.5 K).
Table 3(a) gives χ(q) for J = -J' and q = (0.22, 0.22), in powers of K' and of K" = K'/(1 - 5 K').

In reference.csv the power is n - s in Tables 1 and 4, and the models are
    m180m0 to m180m11    Table 1, s = 0 to 11
    m180m12 to m180m22   Table 4, s = 0 to 10
    m180m23              Table 4, s = 12
    m180m24, m180e2      Table 2(a), K and K"
    m180m25, m180e3      Table 3(a), K' and K"
"""
import csv
import json
from fractions import Fraction
from math import comb

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def in_v(series):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    total = [Fraction(0)]*len(series)
    for c in reversed(series):  # Multiply by K and add the next coefficient.
        total = [c] + [sum(total[n-j]/j for j in range(1, n+1, 2)) for n in range(1, len(series))]
    return total

def fit(values):
    """Coefficients of the polynomial in r with the given values at r = 0, 1, 2, ..."""
    total = [Fraction(0)]*len(values)
    for r, value in enumerate(values):
        term = [Fraction(value)]
        for s in range(len(values)):
            if s != r:  # Multiply by (x-s)/(r-s).
                term = [(low - s*high)/(r-s) for low, high in zip([0] + term, term + [0])]
        total = [x + y for x, y in zip(total, term)]
    return total

def two_variables(runs):
    """Coefficients of v^m w^s from the series in K at K' = rK, r = 0, 1, 2, ..."""
    order = len(runs[0]) - 1
    table = [[Fraction(0)]*(order+1) for _ in range(order+1)]
    for n in range(order+1):
        for s, c in enumerate(fit([run[n] for run in runs[:n+1]])):
            table[n-s][s] = c  # the coefficient of K^(n-s) K'^s
    table = [in_v(row) for row in table]
    table = [in_v(column) for column in zip(*table)]  # Now the first index is s.
    return {(m, s): table[s][m] for s in range(order+1) for m in range(order+1-s)}

def euler(a, c):
    """Put K = K"/(1 - c K") into the series a."""
    return [a[0]] + [sum(comb(n-1, j-1) * c**(n-j) * a[j] for j in range(1, n+1))
                     for n in range(1, len(a))]

chi = two_variables(result["chi"])
log_Z = two_variables(result["ln Z"])
# Subtract 2 ln cosh K = v² + v⁴/2 + v⁶/3 + ... and the same for K'. With exact fractions GLC
# leaves ln 2 out of the series.
for m in range(2, 12, 2):
    log_Z[m, 0] -= Fraction(2, m)
    log_Z[0, m] -= Fraction(2, m)

# Terms beyond these orders follow from the correlations C(r) of the model with J alone. With J'
# alone the bonds form four separate square lattices, each with the same correlations.
C = {(x, y): in_v([Fraction(c) for c in series]) for (x, y, _), series in result["correlations"]}
chi_1 = [sum(series[n] for series in C.values()) for n in range(12)]
for n in (10, 11):
    chi[n, 0] = chi[0, n] = chi_1[n]
# One nearest-neighbour bond joins two of the four lattices. There are two such bonds per site,
# and σ_0 can be on either end.
for s in (9, 10):
    chi[1, s] = 4 * sum(chi_1[k]*chi_1[s-k] for k in range(s+1))
# d(ln Z)/dK = 2 C(1,0). With dv/dK = 1 - v² this gives Σ m a v^(m-1) = 2 [C(1,0) - v]/(1 - v²).
log_Z[12, 0] = log_Z[0, 12] = Fraction(2, 12) * (sum(C[1, 0][1:12:2]) - 1)
# One bond J': ∂(ln Z)/∂K' = 2 C(2,0) at K' = 0.
log_Z[11, 1] = 2*C[2, 0][11]
# Two nearest-neighbour bonds, say along x, that join the same two lattices contribute C(r) C(r'),
# where r and r' are the distances between their ends on each lattice, and r' = r or r + (1,0).
# The sum over r counts each pair twice, and there are two bonds per site.
log_Z[2, 10] = sum(C[x, y][k] * C[x+dx, y][10-k] for x, y in C
                   for dx in (0, 1) if (x+dx, y) in C for k in range(11))

series = {}
for s in range(12):
    series[f"m180m{s}"] = {m: c for (m, power), c in chi.items() if power == s}
for s in range(11):
    series[f"m180m{12+s}"] = {m: c for (m, power), c in log_Z.items() if power == s}
series["m180m23"] = {0: log_Z[0, 12]}

# χ(0) at J' = -0.3 J, where the coefficient of Kⁿ is the polynomial in r = J'/J at r = -0.3.
table_2 = []
for n in range(10):
    polynomial = fit([run[n] for run in result["chi"][:n+1]])
    table_2.append(sum(c * Fraction(-3, 10)**s for s, c in enumerate(polynomial)))
series["m180m24"], series["m180e2"] = table_2, euler(table_2, Fraction(5, 2))
series["m180m25"], series["m180e3"] = result["chi_q"], euler(result["chi_q"], -5)

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
