"""Compare with Harris, Phys. Rev. B 7, 3166 (1973), Eqs. (5.27a), (5.28) and (5.29).

Coefficients of powers of J'/J in
  ground  ground-state energy E0/NJ, where N is the number of pairs
  cos0 to cos3  exciton energy E(k)/2J, as the factors of 1, cos k, cos 2k and cos 3k
  width   bandwidth [E(π) - E(0)]/2J
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# GLC's energies are in units of 2J, and Eq. (5.29) uses J.
series = {"ground": 2*np.array(result["energy_per_pair"]), "width": np.zeros(4)}
for r in range(4):
    # Hops by r and -r pairs add up to 2 t_r cos(rk).
    series[f"cos{r}"] = sum(np.array(t) for shift, t in result["hopping"] if abs(shift) == r)
    # cos(rk) changes by (-1)^r - 1 between k = 0 and k = π.
    series["width"] += ((-1)**r - 1)*series[f"cos{r}"]

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
