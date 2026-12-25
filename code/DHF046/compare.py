"""Compare with Seifert and others, Phys. Rev. B 98, 155101 (2018), Table I.

The table lists coefficients of Kⁿ for J⊥ = 1:
  energy   ground-state energy per unit cell, which holds two interlayer dimers
  gap      lowest triplet energy at Γ. For the AC stacking the x triplet (gap_x)
           differs from the y and z triplets (gap_yz).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for stacking, data in result.items():
    model = f"kitaev_{stacking}"
    series[model, "energy"] = data["energy"]
    # The number of degenerate triplets tells the levels apart. In the AC stacking, a
    # reflection exchanges y and z, and x stands alone.
    names = {3: "gap", 1: "gap_x", 2: "gap_yz"}
    for branch in data["gamma"]["branches"]:
        # The two dimers in a cell give two levels, 1 - K/2 and 1 + K/2 at first order.
        if branch["energy"][1] < 0:
            series[model, names[branch["multiplicity"]]] = branch["energy"]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
