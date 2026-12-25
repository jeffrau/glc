"""Compare with Sherman, Imai and Singh, Phys. Rev. B 94, 140415(R) (2016), Fig. 1.

The curves labelled μ₂: the second frequency moment for one oxygen, from clusters of up to
six, seven or eight triangles. The column "x" is T/J and "resolution" is the line width.

The paper does not say which oxygens it counts in a cluster. Those on the bonds of the cluster
give its curves. Counting all oxygens around the cluster instead makes w = 6 on every bond,
and μ₂ = -4 J <S_k·S_l>, the column "all_oxygens". As the convention is inferred from the
curves, the rows are not graded.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("graphs.json") as f:
    graphs = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

inside = inside_all = 0
for row in reference:
    at = result["T"].index(float(row["x"]))
    on_bonds = all_around = 0
    for name, graph in graphs.items():
        # Copies of the graph per unit cell, less those subtracted from larger clusters.
        count = graph["counts"][row["power"]]
        E, edge = result[name]["energy"][at], result[name]["edge"][at]
        # A unit cell has six bonds, and so six oxygens.
        on_bonds += count * -2/3*(4*E + 3*edge)/6
        all_around += count * -2/3*6*E/6

    source, resolution = float(row["source"]), float(row["resolution"])
    row.update(actual=on_bonds, residual=on_bonds - source, all_oxygens=all_around,
               status="ungraded")
    inside += abs(on_bonds - source) <= resolution
    inside_all += abs(all_around - source) <= resolution

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(inside, "of", len(reference), "within the line width")
print(inside_all, "of", len(reference), "would be, counting all oxygens around each cluster")
