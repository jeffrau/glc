"""Compare with Meurice and Ordaz, hep-lat/9409021 (1994), Section 5, text above Eq. (5.1).

The paper prints the coefficients of χ = 1 + Σ_n b_n βⁿ in D dimensions,
    b₁ = 2D,  b₂ = -2D + 4D²,  b₃ = 4D/3 - 8D² + 8D³,  b₄ = 10D/3 + 16D²/3 - 24D³ + 16D⁴.
In reference.csv the observable "degree2" with power 3 is the coefficient of D² in b₃.

A walk of n steps uses at most n of the D directions, so b_n is a polynomial of degree n in D.
It vanishes at D = 0, where there are no bonds. The values at D = 1 to 4 fix the rest.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(values):
    """Coefficients of the polynomial with the given values at 0, 1, 2, ... (Lagrange)."""
    total = [Fraction(0)]*len(values)
    for i, value in enumerate(values):
        term = [value]
        for j in range(len(values)):
            if j != i:  # Multiply by (D - j)/(i - j).
                term = [(a - j*b)/(i - j) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

b = {n: polynomial([Fraction(0)] + [Fraction(result[str(D)][n]) for D in (1, 2, 3, 4)])
     for n in (1, 2, 3, 4)}

for row in reference:
    degree = int(row["observable"].removeprefix("degree"))
    calculated = b[int(row["power"])][degree]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
