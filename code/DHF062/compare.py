"""Compare with the supplement of Matan et al., Nature Physics 6, 865 (2010), p. 17 and Fig. S3.

  flat     slope in J3 of the E and A energies at J4 = J2, printed as J1 - J3/4 and J1 + J3/2
  a, b, c  energies over J1 in the panels of Fig. S3. x counts 45 points along Γ–M–K–Γ. Each
           curve is named by panel, colour and a number.
In (b) and (c) red lines are triplets with Sᶻ = 0 and blue lines those with Sᶻ = ±1, for dp = 0.
Green lines are all triplets for dp = dz.

The points were read from the lines in the figure and the tolerance is half the line width. At
each momentum the energies of one colour are paired in increasing order.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

J3 = 0.85
# At J4 = J2 the lower twelve states are E and the upper six are A, at every momentum.
flat = {"E_per_J3": (result["flat"][0][0] - 1)/J3, "A_per_J3": (result["flat"][0][-1] - 1)/J3}

# Without DM interaction the three states of a triplet have the same energy.
red = [energies[::3] for energies in result["a"]]
curves = {"a_red": red, "c_green": result["green"]}
for panel in ["b", "c"]:
    # D^z leaves the states with Sᶻ = 0 where they are in (a). The other twelve form pairs.
    curves[panel + "_red"] = red
    curves[panel + "_blue"] = []
    for energies, unchanged in zip(result[panel], red):
        rest = list(energies)
        for energy in unchanged:
            rest.remove(min(rest, key=lambda e: abs(e - energy)))
        curves[panel + "_blue"].append(rest[::2])

# Rank of every point in the figure among those of its colour at the same momentum.
points = {}
for row in reference:
    if row["x"]:
        curve = row["model"].rpartition("_")[0]
        points.setdefault((curve, int(row["x"])), []).append(row)
for (curve, x), rows in points.items():
    rows.sort(key=lambda row: float(row["source"]))
    for row, energy in zip(rows, curves[curve][x]):
        row["actual"] = energy
for row in reference:
    if not row["x"]:
        row["actual"] = flat[row["observable"]]

for row in reference:
    residual = row["actual"] - float(Fraction(row["source"]))
    row.update(residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
