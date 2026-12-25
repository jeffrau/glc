"""Compare with Nemec, Foltin and Schmidt, Phys. Rev. B 86, 174425 (2012), Appendix VIII B.

Coefficients of xⁿ, x = J′/J, in units of J:
  mu0       energy of one triplon without a field
  t2        hopping of a triplon to the next dimer of the same kind along x ± y
  V1 to V8  interaction of two triplons at the ten separations in Fig. 1
  trace     sum of the interaction over all pairs of dimers, per cell of two dimers, against
            the same sum of the printed V1 to V8. The paper gives these as the interactions that
            start at order ten or below.
  listed    the calculated sum over the ten separations of Fig. 1 alone, at order ten
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Hopping within a cell is the energy. The four nearest cells are at x ± y and the opposite.
# Both kinds of dimer and all four directions are equivalent.
onsite = [c for cells, c in result["hopping"] if not any(cells)]
nearest = [c for cells, c in result["hopping"] if sum(map(abs, cells)) == 1]
series = {"mu0": np.mean(onsite, axis=0), "t2": np.mean(nearest, axis=0)}
series["mu0"][0] += 1/4  # Remove the field.

# Separation in Fig. 1, in units of the distance between dimers, from a vertical dimer. An odd
# x + y leads to a horizontal dimer, and then (x, y) and (y, x) are equivalent.
names = {(1, 0): "V1", (1, 1): "V2", (2, 0): "V3", (0, 2): "V3prime", (2, 1): "V4",
         (2, 2): "V5", (3, 0): "V6", (3, 1): "V7", (1, 3): "V7prime", (3, 2): "V8"}
interaction = {name: [] for name in names.values()}
for a, b, (u, v, _), c in result["pairs"]:
    # The lattice vectors are (1, 1) and (-1, 1), and dimer b = 1 is at (1, 0).
    x, y = abs(u - v + b - a), abs(u + v)
    if a == b == 1:
        x, y = y, x  # Seen from a horizontal dimer, the figure is turned by 90 degrees.
    if a != b:
        x, y = max(x, y), min(x, y)
    if (x, y) in names:
        interaction[names[x, y]].append(c)
for name, equivalent in interaction.items():
    series[name] = np.mean(equivalent, axis=0)

def compare(row, calculated):
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

for row in reference:
    compare(row, series[row["observable"]][int(row["power"])])

trace = np.sum([c for *_, c in result["pairs"]], axis=0)
listed = np.sum([c for group in interaction.values() for c in group], axis=0)
derived = []
for n in range(1, 11):
    printed = sum(len(interaction[row["observable"]]) * Fraction(row["source"]) for row in reference
                  if row["observable"] in interaction and int(row["power"]) == n)
    for name, total in [("listed", listed), ("trace", trace)]:
        if name == "trace" or n == 10:
            row = {"model": "orthogonal_dimers", "observable": name, "power": n,
                   "source": printed, "tolerance": 2e-12, "role": "derived"}
            compare(row, total[n])
            derived.append(row)
rows = reference + derived

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(rows)
print(sum(row["status"] == "match" for row in rows), "of", len(rows), "agree")
