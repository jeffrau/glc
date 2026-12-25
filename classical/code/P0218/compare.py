"""Compare with Jasnow and Wortis, Phys. Rev. 176, 739 (1968), Appendix A.

The appendix lists a_n and b_n in
    χ_α = 1/3 + Σ a_n vⁿ,  μ_2^α = Σ b_n vⁿ
for four sets of (η_x, η_y, η_z): axial (0,0,1), prolate (0.5,0.5,1), isotropic (1,1,1) and
plane (1,1,0). α is x for the last and z for the others. These are what GLC calculates, so
there is nothing to convert.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    # χ is an exact fraction and μ₂ a decimal number.
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = Fraction(calculated) - Fraction(row["source"])
    row.update(actual=calculated, residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
