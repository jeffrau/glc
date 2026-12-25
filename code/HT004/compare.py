"""Compare with Elstner and Young, Phys. Rev. B 50, 6871 (1994), Table 1.

The table lists integers a_n for the heat capacity and the susceptibility per spin,
    4C and 4χ = Σ a_n (β/4)ⁿ/n!
so a_n is 4ⁿ⁺¹ n! times the coefficient of βⁿ in C or χ.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    calculated = 4**(n+1) * factorial(n) * Fraction(result[row["model"]][row["observable"]][n])
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
