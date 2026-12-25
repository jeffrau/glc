"""Compare with Rimmer, Dalton and Wood, J. Phys. C 4, L4 (1971), Eqs. (1) and (2).

Eq. (1), with X = S(S + 1) and m the moment of a site, is
    kT χ/m² = (X/3S²) (1 + Σ b_r K^r),  K = J/2S²kT.
Its factors S² belong to spins of unit length. For J = 1 and spins of length S it becomes
    χ = β (X/3) (1 + Σ b_r K^r),  K = β/2.
Eq. (2) gives b5 as a polynomial in X, η, the coordination number q and numbers of polygons
per site. reference.csv has its values for the chain (q = 2, no polygons) and the square
lattice (q = 4 and one square per site). A model is named "lattice,S,η".

Eq. (2) agrees at S = 1/2, η = 0 and η = 1/2. All other values of b5 differ, by
    (64/22325625) X² (4X - 3) η² (1 - 4η²) [q(q - 1)(7056000 X - 4630500) + 882000 q X],
which vanishes in those three limits. This points to the terms of Eq. (2) in q and q².
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    chi = result[row["model"]]
    S = float(row["model"].split(",")[1])
    calculated = chi[6] / (S*(S + 1)/3) * 2**5
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
