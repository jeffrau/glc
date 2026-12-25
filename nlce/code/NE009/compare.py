"""Compare with Richter, Heitmann and Steinigeweg, SciPost Phys. 9, 031 (2020), Figs. 2, 5, 9.

Transverse magnetization per site <X(t)> at the time x. The column "power" is the expansion
order C of the paper, the number of sites in the largest rectangle.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["observable"]]
    cells = int(row["power"])
    if row["observable"] == "F9b":
        cells //= 2  # The expansion of the ladder counts rungs.
    calculated = run["X"][cells - 1][run["t"].index(float(row["x"]))]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
