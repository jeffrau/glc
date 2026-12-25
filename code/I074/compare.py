"""Compare with Carlson, Kivelson, Nussinov and Emery, Phys. Rev. B 57, 14704 (1998).

  E, m        coefficients of yⁿ in the energy per spin and staggered moment,
              Eqs. (7) and (8), and Eq. (85) for ladders
  Esum, msum  the same series at y = 1, summed through order n, Table II.
              The energy there is in units of J/d.
and for holes on the square lattice, the coefficient of y² in
  single      the energy of one hole, Eq. (24)
  near        the interaction of holes at (0,0) and (1,0), Eq. (43)
  diagonal    the interaction of holes at (0,0) and (1,1), Eq. (44)
  axial       the interaction of holes at (0,0) and (2,0), equal to Eq. (44) in the paper
  wall        the energy of a vertical wall per hole, the equation above Eq. (64)
  zigzag      the energy of a diagonal wall per hole minus that of a vertical wall, Eq. (66)
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

bulk = Fraction(result["bulk"]["E"][2])

def cost(name):
    """Energy at order y² to make these holes, relative to the full lattice of 36 sites."""
    return result[name]["spins"]*Fraction(result[name]["E"][2]) - 36*bulk

single = cost("single")
wall = cost("wall") / result["wall"]["holes"]
holes = {"single": single,
         "near": cost("near") - 2*single,
         "diagonal": cost("diagonal") - 2*single,
         "axial": cost("axial") - 2*single,
         "wall": wall,
         "zigzag": cost("zigzag") / result["zigzag"]["holes"] - wall}

for row in reference:
    name, observable, n = row["model"], row["observable"], int(row["power"])
    if name == "vacancy":
        calculated = holes[observable]
    elif observable in ("E", "m"):
        calculated = Fraction(result[name][observable][n])
    else:
        calculated = sum(Fraction(c) for c in result[name][observable[0]][:n+1])
        if observable == "Esum":
            calculated *= 3 if name == "3D" else 2  # d
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
