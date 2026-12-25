"""Compare with Vidal et al., Phys. Rev. B 80, 081104(R) (2009), Eqs. (4) and (6).

The paper prints exact fractions for the coefficients of tⁿ, with t = tan θ, J = cos θ and
h_y = sin θ:
  energy  ground-state energy per spin over cos θ, Eq. (4)
  gap     lowest energy Δ₂ᵃ of two defects over cos θ, Eq. (6)
The compass model has as many spins as the toric code and J = 1 here, so GLC gives the same
numbers.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = Fraction(result[row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="mismatch" if residual else "match")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
