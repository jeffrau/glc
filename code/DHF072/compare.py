"""Compare with Gelfand and Singh, cond-mat/9705122, Eq. (2).

The equation gives the spin gap Δ/J in powers of λ through λ⁵. The first-order coefficient is
printed as the fraction -2/3 and the higher ones as decimals. GLC gives the same quantity.
"""
import csv
import json

with open("result.json") as f:
    gap = json.load(f)["gap"]
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = gap[int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
