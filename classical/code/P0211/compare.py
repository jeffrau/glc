"""Compare with Oitmaa, J. Phys. A 18, 365 (1985), Appendix, Tables 1 and 2.

The tables print the coefficients of Kⁿ in χ(q) to twelve digits for twelve choices of λ
and q. These are what GLC calculates, so there is nothing to convert. In reference.csv
"m169m0" to "m169m5" are the columns of Table 1 (simple cubic) and "m169m6" to "m169m11"
those of Table 2 (square), in the order of the paper. The coefficients are exact fractions
at q = 0 and decimal numbers at the other wavevectors, where the phases are irrational.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    column = int(row["model"].removeprefix("m169m"))
    calculated = result[column][int(row["power"])]
    residual = Fraction(calculated) - Fraction(row["source"])
    row.update(actual=calculated, residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
