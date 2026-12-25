"""Compare with Wouters et al., Phys. Rev. Lett. 113, 117202 (2014), Supplemental Figs. 4 and 5.

The points show <σᶻ_1 σᶻ_3> in the diagonal ensemble, summed through clusters of l spins without
resummation. The column "power" is l and "model" is Δ.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][int(row["power"]) - 1]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
