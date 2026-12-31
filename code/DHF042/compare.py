"""Compare with Röchner, Balents and Schmidt, Phys. Rev. B 94, 201111(R) (2016).

  energy  ground-state energy per site over 2h, Eq. (4)
  gap     excitation gap over 2h, Eq. (5). It lies at k = 0 and is threefold degenerate
The paper prints exact fractions, in powers of x = J/2h. GLC gives the same quantities. Its
fourth band at k = 0 lies higher and is not degenerate.
"""
import numpy as np
import glc
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

gap, = [e["energy"] for e in result["excitations"] if e["degeneracy"] == 3]
series = {"energy": result["energy"], "gap": gap}

# Fig. 2. Each axis label gives phases on the primitive translations in units of π.
path = np.array([[0,0,0], [1,1,1], [0,1,1], [0,0,0], [0,1,0], [0,1,1]]) / 2
positions = sorted({float(r["x"]) for r in reference if r["x"]})
momenta = [[np.interp(x, range(6), axis) for axis in path.T] for x in positions]
spectrum = glc.Result(result["spectrum"]).spectrum(momenta, at=0.1)
levels = {x: sorted(level.energy for level in item.levels for _ in level.bands)
          for x, item in zip(positions, spectrum)}

for row in reference:
    if row["x"]:
        value = levels[float(row["x"])][int(row["band"])]
        delta = value - float(row["source"])
        row.update(actual=value, residual=delta,
                   status="match" if abs(delta) <= float(row["tolerance"]) else "mismatch")
        continue
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
