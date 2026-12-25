"""Compare with Singh, Phys. Rev. B 39, 9760 (1989), Eqs. (9a)-(9c), with J∥ = J = 1.

  2M        2 M⁺, where M⁺ is the magnetization of the up sublattice
  4E        4 E0/J, with the energy per site E0
  half_chi  χ⊥ J/2, where E(H) = E0 - χ⊥ H²/2 per site
"""
import csv
import json
from fractions import Fraction
from numpy.polynomial import Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {"2M": [2*c for c in result["moment"]],
          "4E": [4*c for c in result["energy"]],
          "half_chi": [c/2 for c in result["chi"]]}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# Eq. (13) gives the same susceptibility as a series in z = 2x/(1 + x). All its printed
# digits agree with the line below, so the x⁷ term of Eq. (9c) is a misprint.
x = Polynomial([0] + [1/2**n for n in range(1, 8)])  # x = z/(2 - z)
print("Series of Eq. (13):", *[f"{c:.6g}" for c in Polynomial(series["half_chi"])(x).coef[:8]])
