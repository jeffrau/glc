"""Compare with Sahoo et al., Phys. Rev. B 93, 085120 (2016), Fig. 6.

The corner coefficient a_α follows from a fit of the corner entropy at order n to Eq. (33),
    V_α = -a_α log n + b_α.
These are the curve for orders 3 and 4 in panel (a) and the points at 1/L = 1/4 in panel (b).
Two orders fix the two parameters. x is α.
"""
import csv
import json
from math import log

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    V = result[row["x"]]
    calculated = (V["3"] - V["4"]) / log(4/3)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
