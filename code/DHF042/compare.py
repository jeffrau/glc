"""Compare with Röchner, Balents and Schmidt, Phys. Rev. B 94, 201111(R) (2016).

  energy  ground-state energy per site over 2h, Eq. (4)
  gap     excitation gap over 2h, Eq. (5). It lies at k = 0 and is threefold degenerate
The paper prints exact fractions, in powers of x = J/2h. GLC gives the same quantities. Its
fourth band at k = 0 lies higher and is not degenerate.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

gap, = [e["energy"] for e in result["excitations"] if e["degeneracy"] == 3]
series = {"energy": result["energy"], "gap": gap}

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
