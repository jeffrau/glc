"""Compare with Kitaev, Ann. Phys. 321, 2 (2006), Sec. 5.1.

The paper gives the energy for small Jx and Jy, with one z-link per hexagon,
    E = -N |Jz| - N (Jx² + Jy²)/(4 |Jz|) - Jx² Jy²/(16 |Jz|³) Σ_p Q_p + const, Eq. (37),
where N is the number of z-links and Q_p = w_p = ±1. The coefficients are compared at Jz = 1.
Filling the negative fermion energies gives E/N = -½ × the average of ε over momentum.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Energy per z-link in powers of λ, where Jx = λ and Jy = ratio × λ.
E = {(sector, float(ratio)): -np.array(energy)/2
     for sector, runs in result.items() for ratio, energy in runs.items()}

# The second-order term is a Jx² + b Jy². The two ratios separate a and b.
b = (E["w=1", 1][2] - E["w=1", 0.5][2]) / (1 - 0.5**2)
a = E["w=1", 1][2] - b
# Reversing every Q_p changes only the last term, by twice its coefficient.
plaquette = (E["w=1", 1][4] - E["w=-1", 1][4]) / 2

calculated = {"abs_Jz": E["w=1", 1][0], "Jx2": a, "Jy2": b, "Jx2_Jy2_Q": plaquette}

for row in reference:
    value = calculated[row["observable"]]
    residual = value - float(Fraction(row["source"]))
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
