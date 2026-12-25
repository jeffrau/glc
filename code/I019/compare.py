"""Compare with Koga, Kumada and Kawakami, J. Phys. Soc. Jpn. 68, 2373 (1999), Tables I to VI.

The tables print the coefficients a_n of χ = Σ a_n λⁿ, Eq. (2.6), where χ = -∂²E/∂h² per site is the
staggered susceptibility. Model "blocks_III_a2" is Table III at α = 0.2.
"""
import csv
import json

with open("result.json") as f:
    chi = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = chi[row["model"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
