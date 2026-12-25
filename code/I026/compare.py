"""Compare with Hamer, Oitmaa and Zheng, Phys. Rev. B 43, 10789 (1991).

Coefficients of xⁿ per site.

  energy      E0/N, Table I
  moment      Mx, Table I
  xx          χxx = -(1/N) ∂²E0/∂h², Table I
  yy, zz      the same for fields along y and z, Table II
  gap         energy gap m, Table II

Two printed values disagree with the rest of the paper.
χxx at x²: a bond contributes -(1/16) x²/(3 - 2h) to the energy, because flipping its two
spins breaks six other bonds. With two bonds per site this gives the printed -1/24 for E0/N,
and 1/27 for χxx. The table has 1/2.
χzz at x⁴: the table has 0.3959 10⁻². With 10⁻³ the digits agree, and the printed series then
sums to 0.30151 at x = -1, where the paper's Table IV gives 0.301515(2). With 10⁻² it is 0.30508.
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
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
