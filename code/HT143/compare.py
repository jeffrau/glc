"""Compare with Khuntia et al., Nat. Phys. 16, 469 (2020), Supplementary Information, SI.4.

For one mole of formula units, with three Cu each, the kagome term of the fit is
    χT = 0.375 × 3 (g/2)² (1 - c) [1 - J/kT + ½ (J/kT)² - ...].
A mole of free spins 1/2 has χT = 0.375 (g/2)², and in GLC's units one spin has Tχ = 1/4.
So the bracket is 4Tχ. The factor T lowers the power of 1/T by one.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    chi = json.load(f)["chi"]
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = 4*Fraction(chi[int(row["power"]) + 1])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
