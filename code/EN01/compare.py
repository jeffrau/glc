"""Compare with Singh, Hastings, Kallin and Melko, Phys. Rev. Lett. 106, 135701 (2011), Table I.

The table lists the coefficients of βᵐ at Δ = 4, Eq. (6),
    line    l_m, per unit length of the boundary,
    corner  f_m, for one right-angle corner.
GLC gives the same quantities as exact fractions, so the differences are exact too. Only f_11
disagrees. It is 11622469/122880 = 94.58389486, and the paper prints 94.58389488.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = Fraction(result[row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
