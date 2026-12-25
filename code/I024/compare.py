"""Compare with Singh, Phys. Rev. B 41, 4873 (1990), in powers of x with J = 1.

  M          magnetization of the up sublattice, Eq. (4)
  2E         twice the energy per site, Eq. (5)
  chi/2      χ⊥/2, where E(H) = E0 - χ⊥ H²/2 per site, Eq. (6)
  rho1       2ρ1, Eq. (14)
  rho2       4ρ2, Eq. (15)
  4variance  4(ρ2 - ρ1²), Eq. (17)

The terms x⁴ and x⁵ of the last three disagree. The printed Eq. (17) follows from the printed
Eqs. (14) and (15), so this is not a printing error. A single wrong term x⁴ in each moment
before the division by I_T = 2 + (4/7) x + ... would change x⁵ by -2/7 as much as x⁴.
Both differences do that. At x⁴ they are 32/7⁴ in 2ρ1 and -320/7⁴ in 4ρ2, to all printed digits.

The other three mismatches, M at x² and x⁶ and 2E at x², are cut-off digits: the energy term is
exactly -4/7 = -0.5714286 and is printed as -0.571428.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

E, M, chi, rho1, rho2 = [np.array(result[name]) for name in ("energy", "M", "chi", "rho1", "rho2")]
rho1_squared = np.convolve(rho1, rho1)[:len(rho1)]
series = {"M": M, "2E": 2*E, "chi/2": chi/2,
          "rho1": 2*rho1, "rho2": 4*rho2, "4variance": 4*(rho2 - rho1_squared)}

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
