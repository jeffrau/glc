"""Compare with Jahromi, Masoudi, Kargarian and Schmidt, Phys. Rev. B 88, 214411 (2013),
Appendices A-C. Energies are per spin of the honeycomb lattice, with two spins per hexagon.

  axis       powers of j_z at J = 1/2, energy and gap at zero momentum, Appendix A
  yy         powers of j_y at J = 1/2, energy, Appendix A
  x          powers of h_x at J = 1/2, energy and gap, Appendix B
  y          powers of h_y at J = 1/2, energy and gap of a pair, Δ_2QP, Appendix C
  polarized  powers of J at h_y = 1/2, gap, Appendix C
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def fractions(series):
    return [Fraction(c) for c in series]

# Pure j_z or j_y: one hexagon per cell of the triangular lattice.
energy_z, energy_y = fractions(result["jz"]["energy"]), fractions(result["jy"]["energy"])
energy_z[0] -= Fraction(1, 2)  # Z_p = 1 on every hexagon, with J = 1/2
series = {("axis", "energy"): [e/2 for e in energy_z],
          ("axis", "gap"): fractions(result["jz"]["gap"]),
          ("yy", "energy"): [e/2 for e in energy_y]}

# Pure h_x or h_y: a column of 7 hexagons, which is 14 spins. Each hexagon has the energy
# -J(X_p + Z_p) = -1 without the field.
for model, name in [("x", "hx"), ("y", "hy")]:
    energy = result[name]["energy"]
    energy[0] -= 7
    series[model, "energy"] = [e/14 for e in energy]
    # The branches start together and split at second order. The gap is the lowest one.
    series[model, "gap"] = min(result[name]["gap"], key=lambda branch: branch[2])

series["polarized", "gap"] = result["polarized"]["gap"]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = float(calculated - Fraction(row["source"]))
    row.update(actual=float(calculated), residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
