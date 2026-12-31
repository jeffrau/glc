"""Compare with Oitmaa, Hamer and Zheng, Phys. Rev. B 50, 3877 (1994), Tables II-V.

Coefficients of xⁿ per site. The model column gives the lattice and the spin of the Heisenberg
antiferromagnet (half, one) or the XY ferromagnet (xy).

  energy, moment  E0/N and M, staggered for the antiferromagnets, Tables II and IV
  gap             energy gap m, Tables II and V
  parallel        susceptibility for a field along the ordered moments, staggered for the
                  antiferromagnets, Table II, and χxx, Table IV
  transverse      uniform χ⊥, Table III, and χyy, Table V
  normal          χzz, Table V
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    source = Fraction(row["source"])
    # Preserve the 113-bit coefficients until after subtraction of the printed value.
    if isinstance(calculated, str):
        residual = float(Fraction(calculated) - source)
    else:
        residual = calculated - float(source)
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
