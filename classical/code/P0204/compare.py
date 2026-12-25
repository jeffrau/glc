"""Compare with Plischke and Oitmaa, Phys. Rev. B 19, 487 (1979), Tables I and II.

The tables list the coefficients of Kⁿ in the staggered susceptibility, one column for each
ratio J1/J2. The columns of Table I (bcc) are m125m0, m125m1 and m125m2 in reference.csv,
those of Table II (square) m125m3, m125m4 and m125m5.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

columns = [("bcc", "1/2"), ("bcc", "1"), ("bcc", "3/2"),
           ("square", "0.4"), ("square", "0.8"), ("square", "1.0")]

for row in reference:
    lattice, ratio = columns[int(row["model"].removeprefix("m125m"))]
    calculated = Fraction(result[lattice][ratio][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
