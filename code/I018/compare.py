"""Compare with Pardini, Singh, Katanin and Sushkov, Phys. Rev. B 78, 024439 (2008).

Coefficients of λⁿ in the stiffness ρ_sx and ρ_sy, Table I for spin 1/2 and Table II
for spin 1, with Jx = 1. The model column is square_2S_Jy.
The tables cut their digits off after ten decimals instead of rounding. The tolerance is therefore
one unit in the last place, not half.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[f"{row['model']} {row['observable']}"][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
