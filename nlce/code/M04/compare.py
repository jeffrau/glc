"""Compare with Tang, Khatami and Rigol, Comput. Phys. Commun. 184, 557 (2013).

"model" is "open" for the 4 × 4 lattice and "bulk" for the infinite square lattice. "power" is the
number of sites of the largest clusters. "channel" is one of
  energy, entropy, heat_capacity   per site against T, Figs. 4 and 5. The tolerance is the
                                   precision with which a curve can be read off the figure.
  translated        connected clusters, Table 1 (in the whole 4 × 4 lattice) and Table 2 (per site)
  representatives   those not related by symmetry, Table 2
  solves            those with different graphs, Table 2
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    run = result[row["model"]]
    calculated = run[row["channel"]][row["power"]]
    if row["temperature"]:
        calculated = calculated[run["T"].index(float(row["temperature"]))]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
