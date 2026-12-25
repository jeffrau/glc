"""Compare with Singh, Zheng, Hamer and Oitmaa, Phys. Rev. B 60, 7278 (1999), Eqs. (6)-(8), (13).

Coefficients of λⁿ at J2 = J1/2, in units of J1, where n is "power":
    energy                    energy per plaquette, 4E_0/N, Eq. (6)
    singlet_ij, triplet_ij    gaps Δ_s(k) and Δ_t(k), Eqs. (7) and (8). The label ij stands for
                              cos(i kx) cos(j ky) + cos(j kx) cos(i ky), written once if i = j.
    chi_d                     dimerization susceptibility, Eq. (13). It is compared per spin,
                              -(1/N) ∂²E_0/∂h², as the paper defines it in Eq. (10).
The three printed values of chi_d are four times the calculated ones, as if Eq. (13) were per
plaquette like Eq. (6).
"""
import csv
import json
from fractions import Fraction
from math import cos, pi

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    if row["observable"] in ("energy", "chi_d"):
        calculated = result[row["observable"]][n]
    else:
        # Fourier coefficient of cos(i kx) cos(j ky). The grid of 8 × 8 momenta is exact here,
        # since order n reaches no further than n plaquettes and n ≤ 3.
        band, ij = row["observable"].split("_")
        i, j = int(ij[0]), int(ij[1])
        average = sum(energy[n] * cos(2*pi*i*kx) * cos(2*pi*j*ky)
                      for (kx, ky), energy in zip(result["momenta"], result[band])) / 64
        calculated = average * (2 if i else 1) * (2 if j else 1)
        if ij == "10":
            calculated *= 2  # The paper prints this one as c [cos(kx) + cos(ky)]/2.

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
