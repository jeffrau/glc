"""Compare with Gan and Hazzard, Phys. Rev. A 102, 013318 (2020), Fig. 3(c,f).

The column "power" is n, the number of spins in the largest cluster, and "order" is the order
of the expansion in reproduce.py.
  clean        Fig. 3(c), <σˣ> at the time x, from rectangles
  sizes, sites Fig. 3(f), from rectangles and from sites, Eq. (12) at J⊥t = 0.25,
                   Δ_n = |<σˣ>_n - <σˣ>_n'|/(n - n'),
               where n' belongs to the order before.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Spins in the largest cluster at order 0, 1, 2, ... The rectangles have sides a + b = order + 2.
largest = {"sizes": [1, 2, 4, 6, 9, 12, 16, 20], "sites": range(11)}

for row in reference:
    run = result[row["model"]]
    order = int(row["order"])
    P = dict(zip(run["order"], run["sigma_x"]))
    if row["model"] == "clean":
        calculated = P[order][run["t"].index(float(row["x"]))]
    else:
        n = largest[row["model"]]
        calculated = abs(P[order][0] - P[order - 1][0])/(n[order] - n[order - 1])

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
