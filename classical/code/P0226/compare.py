"""Compare with English, Hunter and Domb, J. Phys. A 12, 2111 (1979), Tables 1 to 3.

The paper expands ln Z = Σ b_n Kⁿ per site, without the entropy of free spins.
Table 1 gives b_n for any D as a polynomial in D divided by
    n Π_j (D + 2j - 2)^INT((n-j)/j),  j = 1 to INT(n/2).
Tables 2 and 3 list b_n and the specific heat C/k = Σ a_n Kⁿ, with a_n = n(n-1) b_n,
for D = 2 and D = 3. A dot over a digit means that it repeats.

Names in reference.csv, with n the power:
    fccd4       coefficient of D⁴ in the numerator of Table 1,
    fccspin4    b₁₂ at D = 4, from Table 1,
    planar126   b_n ("fixed") and a_n ("heat") of Table 2,
    heisenberg  b_n ("fixed") and a_n ("heat") of Table 3.
The numerator at n = 12 has thirteen terms, too many to find from D = 1 to 9. For this order
Table 1 is compared at the nine values of D instead.
"""
import csv
import json
from fractions import Fraction
from math import prod

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

b = {int(D): [Fraction(c) for c in series] for D, series in result.items()}

# Numerators of Table 1. Through n = 11 their degree in D is at most 8,
# so the values at D = 1 to 9 fix them. This is Lagrange's formula.
numerator = {}
for n in range(2, 12):
    numerator[n] = [0]*9
    for D in range(1, 10):
        denominator = n * prod((D + 2*j - 2)**((n-j)//j) for j in range(1, n//2 + 1))
        term = [denominator * b[D][n]]
        for other in range(1, 10):
            if other != D:  # Multiply by (x - other)/(D - other).
                term = [(p - other*q)/(D - other) for p, q in zip([0] + term, term + [0])]
        numerator[n] = [p + q for p, q in zip(numerator[n], term)]

for row in reference:
    n = int(row["power"])
    if row["observable"] == "numerator":
        calculated = numerator[n][int(row["model"].removeprefix("fccd"))]
    elif row["observable"] == "pressure":
        calculated = b[int(row["model"].removeprefix("fccspin"))][n]
    else:
        calculated = b[{"planar126": 2, "heisenberg": 3}[row["model"]]][n]
        if row["observable"] == "heat":
            calculated *= n*(n-1)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
