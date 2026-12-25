"""Compare with Wojtowicz and Joseph, Phys. Rev. 135, A1314 (1964), Eqs. (18)–(23), Figs. 2 and 3.

The paper expands the susceptibility and its inverse in both exchanges, Eqs. (11) and (12),
    χ = (C/T) [1 + Σ a_nm (βJ1)ⁿ (βJ2)ᵐ],   1/χ = (T/C) [1 + Σ b_nm (βJ1)ⁿ (βJ2)ᵐ],
with C = N g²μ² S(S+1)/3k. It gives the mixed terms, n and m ≥ 1 and n + m ≤ 4, as formulas in
S(S+1) and the lattice constants of Table I. reference.csv has their values for spin 1/2.
The model is lattice/m and the power is n + m.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def inverse(a):
    """Power series 1/a, for a[0] = 1."""
    b = [Fraction(1)]
    for n in range(1, len(a)):
        b.append(-sum(a[k]*b[n-k] for k in range(1, n+1)))
    return b

def interpolate(points):
    """Exact coefficients of the polynomial through the points (x, y)."""
    total = [0]*len(points)
    for x, y in points:
        term = [y]
        for u, _ in points:
            if u != x:  # Multiply by (J2 - u)/(x - u).
                term = [(low - u*high)/(x - u) for low, high in zip([0] + term, term + [0])]
        total = [t + c for t, c in zip(total, term)]
    return total

values = {}
for lattice, runs in result.items():
    # χ begins at β¹ with S(S+1)/3 = 1/4, so 4 χ/β is the bracket in Eq. (11).
    a = {J2: [4*Fraction(c) for c in chi[1:]] for J2, chi in runs}
    b = {J2: inverse(series) for J2, series in a.items()}
    for name, series in ("a", a), ("b", b):
        for power in (2, 3, 4):
            # J1 = 1, so the coefficient of J2ᵐ has n = power - m.
            values[lattice, name, power] = interpolate([(J2, s[power]) for J2, s in series.items()])

for row in reference:
    lattice, m = row["model"].split("/")
    calculated = values[lattice, row["observable"], int(row["power"])][int(m)]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
