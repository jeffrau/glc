"""Compare with Samimi, Duft, Adelhardt, Schmidt and Jahromi, arXiv:2412.17495, Fig. 7.

The figure shows the ground-state energy per rung against λ at θ = 138°. There is one
curve for the series summed through each order n from 2 to 8. Its name here is n.
"""
import csv
import json
from numpy.polynomial.polynomial import polyval

with open("result.json") as f:
    energy = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    order = int(row["power"])
    # A rung has two spins.
    calculated = 2*polyval(float(row["x"]), energy[:order+1])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
