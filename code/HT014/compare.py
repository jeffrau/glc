"""Compare with Singh and Oitmaa, Phys. Rev. B 96, 144414 (2017), supplementary file Series1.dat.

The file lists ln Z and T χ per spin at K/J = 1 as series in βJ/4. Dividing its nth number
by 4ⁿ gives the coefficient of βⁿ, and χ has one more power of β than T χ.
reference.csv holds the numbers after this step, rounded two digits beyond the tolerance.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
