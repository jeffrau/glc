"""Compare with the equilibrium (GE) results in Rigol, Phys. Rev. Lett. 112, 170601 (2014).

  f2_GE_0        Fig. 2, variance of the energy per site, ΔE² = T² C, against x = log₁₀ T
  f6_GE_0        Fig. 6, variance of the particle number per site, ΔN² = T χ, against x = log₁₀ T
  f8a_0, f8a_2   Fig. 8(a), log₁₀ of the relative difference Δ(E)_l = |E_l - E_18|/|E_18|, Eq. (1),
                 against x = l, at T = 1 and T = 5
  f8b_0, f8b_2   Fig. 8(b), the same for ΔE²
Here l is the largest number of sites ("sites" in the table). Energy, heat capacity C and spin
susceptibility χ are per site with k_B = 1. The tolerance is the size of the marker.

Rounding in double precision changes the calculated energies and heat capacities by up to about
1e-11 of their value. The smallest differences in Fig. 8 are only a few times larger, so their
second digit is uncertain, for example in 2.6e-11 for ΔE² at 17 sites and T = 1.

One point disagrees, Δ(ΔE²)_17 at T = 1. The paper has 5.7e-11 and GLC 2.6e-11. Near l = 18 the
contribution of each further site changes sign and is about 6 times smaller than the last. The
difference from l = 18 then falls by a factor of about 6 per site, and by 5 in the last step. GLC
has 5.1 there and the paper 2.5.
"""
import csv
import json
from math import log10

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    T, l = float(row["temperature"]), row["sites"]
    at = result["T"].index(T)
    if row["observable"] == "f2_GE_0":
        calculated = T**2 * result["heat_capacity"][l][at]
    elif row["observable"] == "f6_GE_0":
        calculated = T * result["susceptibility"][l][at]
    else:  # T² cancels in the relative difference of ΔE².
        series = result["energy" if row["observable"].startswith("f8a") else "heat_capacity"]
        calculated = log10(abs(series[l][at] - series["18"][at]) / abs(series["18"][at]))
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
