"""Compare with Fig. 2 of Pardini et al., Phys. Rev. B 100, 144437 (2019).

  mx  mean <σˣ> per spin, Fig. 2(a)
  ST  von Neumann entropy of one tetrahedron with the rest, Eqs. (2) and (3), Fig. 2(b)
The sum over clusters, Eqs. (6) and (7), runs through four or five tetrahedra ("power").
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# For each cluster: its tetrahedra, its spins, its placements per primitive cell, and how often
# each smaller cluster occurs inside it.
clusters = {
    "1": (1, 4, 2, {}),
    "2": (2, 7, 4, {"1": 2}),
    "3": (3, 10, 12, {"1": 3, "2": 2}),
    "4 chain": (4, 13, 36, {"1": 4, "2": 3, "3": 2}),
    "4 star": (4, 13, 8, {"1": 4, "2": 3, "3": 3}),
    "5 chain": (5, 16, 108, {"1": 5, "2": 4, "3": 3, "4 chain": 2}),
    "5 fork": (5, 16, 72, {"1": 5, "2": 4, "3": 4, "4 star": 1, "4 chain": 2}),
    "5 star": (5, 16, 2, {"1": 5, "2": 4, "3": 6, "4 star": 4})}

for row in reference:
    at = result["h"].index(float(row["x"]))
    weights = {}
    calculated = 0
    for name, (tetrahedra, spins, placements, inside) in clusters.items():
        if tetrahedra > int(row["power"]):
            continue
        if row["observable"] == "mx":
            value = result[name]["mx"][at] - spins  # relative to free spins, with <σˣ> = 1
        else:
            value = result[name]["entropy"][at]
        weights[name] = value - sum(n*weights[smaller] for smaller, n in inside.items())
        calculated += placements*weights[name]
    # A primitive cell has four spins and two tetrahedra.
    calculated = 1 + calculated/4 if row["observable"] == "mx" else calculated/2

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
