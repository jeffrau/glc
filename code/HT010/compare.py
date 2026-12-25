"""Compare with Singh and Oitmaa, Phys. Rev. B 85, 104406 (2012), Table I.

The table lists a_n and b_n in Eqs. (4) and (5),
    ln Z/N = Σ a_n (-βJ/4)ⁿ,  Tχ/N = Σ b_n (-βJ/4)ⁿ,  a_0 = ln 2.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {"a": [(-4)**n * Fraction(c) for n, c in enumerate(result["log Z"])],
          "b": [(-4)**n * Fraction(c) for n, c in enumerate(result["T chi"])]}
series["a"][0] = result["log Z at beta = 0"]  # not a fraction, so GLC gives it separately

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
