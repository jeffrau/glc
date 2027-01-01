"""Relative structure factors at λ = 0.27 in the preprint and journal.
x is kd/π. The two transverse spin components and two sites per dimer give
a factor of four in absolute intensities. That factor cancels in ratios.
S, S1 and S2 have cosine harmonics through 27, resolved by 60 midpoints.
The finite-coupling prescription follows the companion paper, Phys. Rev. B 68, 214408.
The reference file divides the Fig. 2 ordinate of the second triplet by 50.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

theta = np.pi*np.array(result["momenta"])[:60, 0]  # kd/2

harmonics = []
for name in ("S", "S1", "S2"):
    a = np.array(result[name])[:60]
    harmonics.append(np.array([(2 if n else 1)*np.cos(n*theta) @ a / 60 for n in range(28)]))

levels = {(l, x): (total, poles) for l, x, total, poles in result["levels"]}

def values(x, coupling, n):
    """Finite cosine expansion through harmonic 27 on the midpoint grid."""
    cosines = np.cos(np.arange(28) * (np.pi*x/2))
    powers = coupling**np.arange(n+1)
    return [cosines @ a[:, :n+1] @ powers for a in harmonics]

for row in reference:
    name, x = row["observable"], float(row["x"])
    power = 11 if name in ("S", "outside_one", "pre_r2") else 13
    s, one, two = values(x, 0.27, power)
    if name == "S":
        calculated = 4*s
    elif name in ("outside_one", "r1"):
        calculated = (40 if power == 11 else 1)*(1-one/s)
    elif name in ("pre_r2", "r2"):
        calculated = (35000 if power == 11 else 600)*(s-one-two)/s
    else:
        total, poles = levels[0.27, x]
        if name == "r3":
            calculated = (total-sum(poles))/s
        else:
            calculated = (poles[0] if name == "t1" else poles[1])/s
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

