"""Compare with the Supplemental Material of Nayak et al., Phys. Rev. Lett. 124, 087203 (2020).

  one     ω(k) = J⊥ + δJ cos k                                        one triplet
  S       ω(k) = J⊥ - 2 J∥ + 2 δJ - (δJ)²/(4 J∥) (1 + cos k)          pair of total spin 0
  T       ω(k) = J⊥ - J∥ + 3 δJ/2 - (δJ)²/(2 J∥) (1 + cos k)          pair of total spin 1
  Q       ω(k) = J⊥ + J∥ + δJ/2 + (δJ)²/(2 J∥) (1 + cos k)            pair of total spin 2
The Zeeman energy is left out. reference.csv has the coefficients of (δJ)ⁿ with J∥ = 1 and
without J⊥, for k = 0, π/2 and π. In the paper a pair replaces one triplet of momentum π, which
is the lowest state, so the energy of that triplet is subtracted from the energy E of the pair.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

dJ = np.array(result["dJ"])[:, None]
one = np.array(result["one"])  # rows are values of δJ, columns are momenta
# The energy of one triplet is linear in δJ.
values = {("one", 1): one[-1]/dJ[-1]}

# Neighbouring triplets couple through g = (J∥ + J×)/2 = 1 - δJ/2, and separated ones hop with
# amplitude δJ/2. The bound pair then has E = V g + (δJ)² cos²(k/2)/(V g), where V = -2, -1 or 1.
# So g times the energy difference is quadratic in δJ, and three values of δJ give it exactly.
g = 1 - dJ/2
for s in "STQ":
    c = np.linalg.solve(dJ**[0, 1, 2], g*(result[s] - one[:, [2]]))
    # Divide the polynomial by g, order by order.
    values[s, 0] = c[0]
    values[s, 1] = c[1] + values[s, 0]/2
    values[s, 2] = c[2] + values[s, 1]/2

for row in reference:
    k = ["0", "pi/2", "pi"].index(row["model"])
    calculated = values[row["observable"], int(row["power"])][k]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
