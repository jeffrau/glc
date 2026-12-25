"""Compare with Figs. 3 to 5, 10 and 11 of Schäfer et al., Phys. Rev. B 102, 054408 (2020).

Heat capacity, entropy and susceptibility per site, Eqs. (3), (4) and (6), with k_B = 1. The
column "power" is the largest number of tetrahedra, or of sites for the single-site expansion.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    calculated = run[row["component"]][row["power"]][run["T"].index(float(row["x"]))]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
