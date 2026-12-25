"""Compare the plateau fields of Verkholyak and Strečka, Phys. Rev. B 94, 144410 (2016), with J = 1.

Models 0.25, 0.5 and 0.7 are values of J'. The number is the shift of a field in units of
(J'xx)², from the printed formulas evaluated at that J':
  low           start of the 1/4 plateau, h⁽²⁾ in Eq. (19)
  lower third   from the 1/4 to the 1/3 plateau, 4 D01 - 3 D00 in Eq. (26), with Eq. (24)
  upper third   from the 1/3 to the 1/2 plateau, 3 D11 - 2 D01 in Eq. (26)
  upper half    end of the 1/2 plateau, -2 J'/(4 + 3 J') in Eq. (36)
  sat           saturation, 1 in Eq. (36)
Model "dimer" has the coefficients of powers of J' in Appendix G:
  start         from zero to the 1/2 plateau, 1 - J'²/2 in Eq. (G3)
  end           end of the 1/2 plateau, 1 + J' in Eq. (G6)
  full          saturation, 1 + J' + J'² in Eq. (G6)
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

values = {}
for Jp, energies in result["Ising"].items():
    # On the plateaux at 0, 1/4, 1/3 and 1/2 of saturation, 0, 1/2, 2/3 and all of the vertical
    # dimers are polarized. The next vertical dimers of a polarized one are then both singlets
    # (1/4), one singlet and one triplet (1/3) or both triplets (1/2).
    M = np.array([0, 1/2, 2/3, 1])  # per vertical dimer
    E = M*[0, energies["D00"], energies["D01"], energies["D11"]]
    # Two plateaux meet at the field ΔE/ΔM.
    for name, shift in zip(["low", "lower third", "upper third"], np.diff(E)/np.diff(M)):
        values[Jp, name, 2] = shift

    # A horizontal dimer has two vertical neighbours, and each gives a moving singlet the energy
    # `moving`. At saturation one singlet costs h - (J + J') + 2 moving. On the 1/2 plateau one
    # triplet costs J + J' - h + 2 moving, less the energy D11 of both vertical neighbours.
    moving = min(energies["moving singlet"])
    values[Jp, "upper half", 2] = 2*(moving - energies["D11"])
    values[Jp, "sat", 2] = -2*moving

half, saturated = result["dimers"]["one-half plateau"], result["dimers"]["saturated"]
energy, gap, hole = np.array(half["energy"]), np.array(half["gap"]), np.array(saturated["gap"])
one = np.array([1, 0, 0])  # the terms of order J'⁰, J'¹ and J'²
# Per cell, the 1/2 plateau has the energy `energy` + J/4 and spin 1. Singlets have energy -3J/2.
start = energy + (half["h"] + 1/4 + 3/2)*one
# The other plateaux end where a gap closes.
end = half["h"]*one + gap
full = saturated["h"]*one - hole
for n in range(3):
    values["dimer", "start", n] = start[n]
    values["dimer", "end", n] = end[n]
    values["dimer", "full", n] = full[n]

for row in reference:
    calculated = values[row["model"], row["observable"], int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
