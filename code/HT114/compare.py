"""Compare with Böhm and Leschke, J. Phys. A 25, 1043 (1992), Table 1.

The table prints the integers M_2l(n) through order 2l = 30. GLC gives the same moments in
quadruple precision, which holds every digit, so they are compared exactly.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    M = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n, order = row["observable"].removeprefix("r = "), int(row["power"])
    calculated = Fraction(M[n][order])
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
