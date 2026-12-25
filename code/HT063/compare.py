"""Compare with Elstner, Singh and Young, Phys. Rev. Lett. 71, 1629 (1993), Table I.

The table lists the integers a_n in A = Σ_n a_n (β/4)ⁿ/n!, for A = 4S(Q), 4ξ², χ and 4E.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

A = {"4S": [4*x for x in result["S(Q)"]],
     "4xi2": [4*x for x in result["xi^2"]],
     "chi": [Fraction(x) for x in result["chi"]],
     "4E": [4*Fraction(x) for x in result["E"]]}

for row in reference:
    n = int(row["power"])
    calculated = A[row["observable"]][n] * factorial(n) * 4**n
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
