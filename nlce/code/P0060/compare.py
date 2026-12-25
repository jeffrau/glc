"""Compare with Fig. 6 of Romen and Läuchli, Phys. Rev. Research 2, 043009 (2020), N = 2.

The figure shows the entropy per site minus its value at infinite temperature, s - ln 2,
against the energy per site e in units of J.
  relation           s - ln 2 at the energy e of a point on the curve (column x)
  energy, reduction  the two coordinates of the square symbol at T/J = 1/2 (column x)
The square symbol disagrees in both coordinates. The differences equal the contribution of the
L-shaped cluster of four squares, which the paper's sum contains twice.
"""
import csv
import json
from math import log
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

T = result["T"]  # from high to low, so the energy decreases along the list
energy = np.array(result["energy"])
shift = np.array(result["entropy"]) - log(2)

for row in reference:
    x = float(row["x"])
    if row["observable"] == "relation":
        # The calculated energies are less than 0.001 apart, close enough to join by lines.
        calculated = float(np.interp(x, energy[::-1], shift[::-1]))
    elif row["observable"] == "energy":
        calculated = result["energy"][T.index(x)]
    else:
        calculated = float(shift[T.index(x)])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
