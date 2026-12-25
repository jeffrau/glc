"""Compare with Knetter, Schmidt and Uhrig, Eur. Phys. J. B 36, 525 (2003), Eq. (15).

The paper prints the ground-state energy per spin over J⊥ as exact fractions, in powers of
x = J∥/J⊥ through x¹⁴. It has no linear term, so the reference value there is zero.
GLC gives the same quantity.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    energy = json.load(f)["energy"]
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = energy[int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
