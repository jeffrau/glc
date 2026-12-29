"""Compare with Rogiers, Lookman, Betts and Elliott, Can. J. Phys. 56, 409 (1978).

Tables 3a and 3b list ā_n in  ln Z/N = ln 2 + Σ ā_n Kⁿ/n!,  Eq. [6.2],  named Z in reference.csv.
Tables 4a and 4b list c̄_n in  Y = Σ c̄_n Kⁿ/n!,  Eq. [7.9].
Both series are calculated with exact fractions. Underlining in the article flags uncertain digits.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice, run in result.items():
    series[lattice, "Z"] = [Fraction(c) for c in run["ln Z"]]
    series[lattice, "Y"] = [Fraction(c) for c in run["Y"]]

for row in reference:
    n = int(row["power"])
    calculated = factorial(n) * series[row["model"], row["observable"]][n]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
