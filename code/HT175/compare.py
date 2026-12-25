"""Compare with Tsuboi, J. Phys. A 37, 1747 (2004), Eqs. (4.4)-(4.9).

Specific heat C = -T ∂²f/∂T² and Tχ with χ = -∂²f/∂h² per site at h = 0, in powers of t = J/T,
for spin 1, 3/2 and 2. The paper goes further than the orders compared here.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    series = result[row["model"]]
    if row["observable"] == "C":
        calculated = n*(n - 1)*series["log_partition"][n]  # C = β² ∂²(log Z)/∂β²
    else:
        calculated = series["susceptibility"][n+1]  # χ has one more power of 1/T than Tχ

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

# The paper has no t² term in Tχ.
for spin, series in result.items():
    print(f"spin {spin}: coefficient of t² in Tχ is {series['susceptibility'][3]:.1e}")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
