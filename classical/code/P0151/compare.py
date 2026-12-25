"""Compare with Sykes, Gaunt, Roberts and Wyles, J. Phys. A 5, 624 (1972).

The paper prints the reduced susceptibility χ = Σ_r <σ_0 σ_r> in powers of v = tanh K, for the
triangular (2.1), square (3.1) and honeycomb (5.1) lattices. The even part of the honeycomb
series χ_H is a sum over one sublattice, which is a triangular lattice:
    χ_T(v) = [χ_H(w) + χ_H(-w)]/2,  w² = v(1+v)/(1+v³) = v/(1-v+v²).                 (4.1), (4.2)
Eq. (4.3) prints χ_T in powers of w. These are the even powers of χ_H, here through w^32.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of a polynomial or power series a and a power series b, to the order of b."""
    return [sum(a[j]*b[n-j] for j in range(min(n+1, len(a)))) for n in range(len(b))]

def compose(a, x):
    """The power series a(x), where x is itself a power series with no constant term."""
    total = [Fraction(0)]*len(a)
    for c in reversed(a):
        total = times(total, x)
        total[0] += c
    return total

def in_v(a):
    """Rewrite a series in K as a series in v = tanh K, using K = v + v³/3 + v⁵/5 + ..."""
    return compose(a, [Fraction(n % 2, max(n, 1)) for n in range(len(a))])

series = {(name, "chi"): in_v([Fraction(c) for c in chi]) for name, chi in result.items()}
chi_T, chi_H = series["tri_ising", "chi"], series["hon_ising", "chi"]

# Invert Eq. (4.2), v = w² (1 - v + v²). Each pass fixes one more power of w².
v = [0]*len(chi_T)
for _ in range(len(v)):
    bracket = [b - a for a, b in zip(v, times(v, v))]
    bracket[0] += 1
    v = [0] + bracket[:-1]
even = {2*n: c for n, c in enumerate(compose(chi_T, v))}
series["hon_ising", "even"] = even

# The honeycomb series itself goes to w^16. Its even powers must be the same.
assert all(even[n] == chi_H[n] for n in range(0, len(chi_H), 2))

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
