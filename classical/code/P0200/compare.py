"""Compare with Ritchie and Essam, J. Phys. C 10, 3819 (1977), Appendix.

The appendix tabulates the pair correlation in a field, by the number s of overturned spins,
    <σ_0 σ_r> - <σ_0><σ_r> = 4 Σ_s C_s(u; r) μˢ,  u = exp(-4J/kT),  μ = exp(-2mH/kT).
The coefficient of vⁿ, v = tanh(J/kT), is a polynomial in sech²(mH/kT) of degree n+1 without
a constant term, so the complete polynomials C_1 to C_6 fix it through n = 5. reference.csv
holds the resulting series in v at H = 0, as in Section 3 of the paper.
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
    K = [Fraction(n % 2, max(n, 1)) for n in range(len(a))]
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, K)
        total[0] += Fraction(c)
    return total

# One entry for all vectors related by symmetry, for example (2, 1, 1).
correlation = {tuple(sorted(map(abs, r), reverse=True)): in_v(series) for r, series in result}

# The vectors r in the order of the paper's table for s = 6.
vectors = [(0, 0, 0), (1, 1, 0), (2, 2, 0), (2, 0, 0), (2, 1, 1), (3, 3, 0), (3, 1, 0), (3, 2, 1),
           (2, 2, 2), (4, 4, 0), (4, 2, 0), (4, 3, 1), (4, 0, 0), (4, 1, 1), (4, 2, 2), (3, 3, 2),
           (5, 5, 0), (5, 3, 0), (5, 4, 1), (5, 1, 0), (5, 2, 1), (5, 3, 2), (4, 4, 2), (4, 3, 3)]

for row in reference:
    r = vectors[int(row["model"].removeprefix("m115m"))]
    calculated = correlation[r][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
