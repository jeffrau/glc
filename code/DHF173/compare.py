"""Compare with Metavitsiadis, Psaroudaki and Brenig, Phys. Rev. B 101, 235143 (2020), Fig. 2.

At J1 = 2 J2 the paper gives the energy of a magnon localized on one valley to first order in δh,
    ε₁ᵃ = h - 4 J2 - (2/3) δh   if the field on the valley site is h - δh,
    ε₁ᵇ = h - 4 J2              if it is h,
and says that the first is the lowest energy with one flipped spin. The rows are
  exchange   the energy without h at δh = 0, in units of J2
  moving     the slope of the lowest energy in δh
  fixed      the slope of the second energy
at momentum 0, where the lowest energy has its minimum. States on neighbouring valleys overlap
by 1/6. The slope is therefore -6/(9 - cos² πq) at momentum q, and -2/3 only at q = 1/2.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

flat, plus, minus = [np.array(run["bands"]) for run in result["energy"]]
dh = result["energy"][1]["dh"]
# The two lowest bands coincide at δh = 0. They cross there, so for δh < 0 their order is reversed.
moving = (plus[:, 0] - minus[:, 1])/(2*dh)
fixed = (plus[:, 1] - minus[:, 0])/(2*dh)
lowest = np.argmin(moving)  # over momenta
values = {"exchange": flat[lowest, 0] - result["h"], "moving": moving[lowest], "fixed": fixed[lowest]}

for row in reference:
    calculated = values[row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
