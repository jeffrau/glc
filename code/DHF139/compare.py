"""Compare with Derzhko, Krupnitska, Lisnyi and Strečka, EPL 112, 37002 (2015), Eq. (12).

In a weak field the ground-state energy per cell is
    E = -I + J/4 - δ² I/2 - |h|/2.
The reference file has the coefficients in δ of (E - J/4 + |h|/2)/I. GLC's energy has I = 1
and no J/4. There is no linear term, so the reference value there is zero.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

energy = result["energy"]
energy[0] += result["field"]/2  # each cell has Sᶻ + μᶻ = 1/2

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
