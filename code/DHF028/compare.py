"""Compare with Dusuel, Schmidt, Vidal and Zaffino, Phys. Rev. B 78, 125102 (2008).

Isolated dimers, J' = 1/2, powers of J:
  dimer     E_0 per dimer, C_h and C_h,t1,t2 in the energy
            E_0 - C_h Σ W_h - C_h,t1,t2 Σ W_h W_t1 W_t2, Eqs. (29)-(31)
  strong    <σᵅσᵅ> on a J' link, constant + per_flux (W_p1 + W_p2), Eq. (32)
  weak      <σᵅσᵅ> on a J link, constant + per_flux W_p, Eq. (33)
h and p are dodecagons, t1 and t2 two of the six triangles around h. W is 1 without a vortex
and -1 with one.
Isolated triangles, J = 1/(2√3), powers of J':
  triangle  energy per triangle, coupling of neighbouring triangles, coupling of three
            triangles divided by √3, Eq. (48), and the gap, Eq. (49)
"""
import csv
import json
from fractions import Fraction
from math import sqrt
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}

# W_h, and the sum of W_t1 W_t2 over pairs of triangles that are one, two and three steps
# apart around a dodecagon.
patterns = {"free": (1, 6, 6, 3), "full": (-1, 6, 6, 3), "alternating": (-1, -6, 6, -3),
            "stripes": (-1, 2, -2, -3), "offset": (1, -2, -2, 3)}
energy, equations = {}, []
for name, (W, *pairs) in patterns.items():
    # The energy per dimer is half the mean negative level. Remove the shift of 4 by the field.
    level = np.mean(result[name], axis=0)
    level[0] -= 4
    energy[name] = level/2
    # There is one dodecagon for three dimers.
    equations.append([1, -W/3, *(-W*pair/3 for pair in pairs)])
E0, Ch, *triplets = np.linalg.solve(equations, list(energy.values()))
print("C_h,t1,t2 at J^8 for triangles one, two and three steps apart:",
      *(f"{c[8]:.10f}" for c in triplets))
series["dimer", "constant"] = E0
series["dimer", "hexagon"] = Ch
series["dimer", "triplet"] = triplets[0]

# Correlations -dE/dJ' and -dE/dJ of one link, from energies at steps of -0.002, -0.001, 0.001
# and 0.002. Using both step sizes removes the leading error of the central difference.
slope = {}
for link, W, energies in result["bonds"]:
    E = np.array(energies)
    slope[link, W] = (4*(E[1] - E[2])/0.002 - (E[0] - E[3])/0.004)/3
series["strong", "constant"] = slope["1-4", 0]
series["strong", "per_flux"] = (slope["2-5", 2] - slope["2-5", -2])/4
# The step multiplies J = λ, so its derivative has one more power of λ than d/dJ.
series["weak", "constant"] = (slope["3-1", 1] + slope["3-1", -1])[1:]/2
series["weak", "per_flux"] = (slope["3-1", 1] - slope["3-1", -1])[1:]/2

# Isolated triangles. The energy per triangle is half its negative level.
level = np.array(result["negative level"]["same"])[:, 0]
level[0] -= 4
series["triangle", "constant"] = level/2
# The zero levels of the triangles form a Kitaev model on the honeycomb lattice. A coupling K
# of two or of three neighbouring spins gives hopping with amplitude ±2iK between nearest or
# second neighbours. The spectrum does not depend on the sign of the nearest-neighbour
# coupling. The minus sign is the convention of Eq. (48).
zero = result["zero level"]
series["triangle", "nearest"] = [-abs(im)/2 for _, im in zero["nearest"]]
series["triangle", "chiral_over_sqrt3"] = [abs(im)/2/sqrt(3) for _, im in zero["second"]]
# The two bands are ±Δ at a Dirac point.
lower, upper = np.array(result["Dirac point"])
series["triangle", "gap"] = (upper - lower)/2

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
