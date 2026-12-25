"""Compare with Kallin, Hastings, Melko and Singh, Phys. Rev. B 84, 165134 (2011), Table II.

The table lists the coefficients of λⁿ in the second Rényi entropy,
    line    a_n, per unit length of the boundary,
    corner  b_n, "for a single corner".
GLC gives the same quantities. The printed b_4, b_6 and b_8 are twice GLC's value for one corner,
so the table probably lists the sum of two. The verdicts below take the paper at its word.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
