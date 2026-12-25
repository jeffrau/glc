"""Compare with Oosawa et al., Phys. Rev. B 65, 094426 (2002), Figs. 5 and 6.

The figures show the triplet energy in meV, calculated with the couplings of Table III.
    5a  Q = (h, 0, 1)         5b  Q = (0, 0, l)
    5c  Q = (h, 0, 2h + 1)    5d  Q = (h, 0, -2h + 1.4)
These use sixth order. The curves 2, 4 and 6 of Fig. 6 are for (h, 0, 1), summed through that
order. The paper observes the branch ω₊, on which the two dimers of a cell move in phase.

GLC gives hopping amplitudes t_R to a dimer at R. For Q in the a*-c* plane ω₊(Q) is the sum
of t_R cos(2π Q·R) over both kinds of dimer, as in Eq. (7).
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

R = np.array([r for r, _ in result])
t = np.array([series for _, series in result])

for row in reference:
    x = float(row["x"])
    h, l = {"5b": (0, x), "5c": (x, 2*x + 1), "5d": (x, -2*x + 1.4)}.get(row["model"], (x, 1))
    through_order = t[:, :int(row["power"]) + 1].sum(axis=1)
    calculated = np.cos(2*np.pi * R @ [h, 0, l]) @ through_order
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
