"""Compare with Betts, Physica 86-88B, 556 (1977), Eq. (6).

    C/(N k_B) = (3/4) K² + (1/32) K⁴ + (51/180) K⁶ + 8.60052077 K⁸ + 65.7598958 K¹⁰ + ...
Read as printed, the first three terms disagree with GLC. They are the terms of
(ln Z)/N, which gives the specific heat by C/(N k_B) = K² d²/dK² (ln Z)/N. The rows
named "ln Z" compare the same three numbers in that reading.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    C = json.load(f)["C"]
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    calculated = C[n]
    if row["observable"] == "ln Z":
        calculated /= n*(n - 1)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
