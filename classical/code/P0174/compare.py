"""Compare with Van Dyke and Camp, Phys. Rev. Lett. 35, 323 (1975), Table I.

The paper expands χ = Σ_r <S_0 S_r> in powers of K. Table I and Eq. (4) give N! times the
coefficient of K^N as a polynomial in the moments I_2l = <S^2l> of one spin without coupling.
reference.csv holds these polynomials for s = 1/2, 1 and 3/2, named by 2s ("sc3" is spin 3/2).

The erratum, Phys. Rev. Lett. 36, 344 (1976), changes the key (10,0,0,0,0,0) at order 10 to
(11,0,0,0,0,0). Every term at order N then has 2N + 2 powers of S.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

chi = {model: [Fraction(c) for c in coefficients] for model, coefficients in result.items()}

# Spin 1/2 on the fcc lattice was calculated for σ = ±1. With S = σ/2,
#     <S_0 S_r> = <σ_0 σ_r>/4  and  K S_i S_j = (K/4) σ_i σ_j.
chi["fcc1"] = [c / 4**(n+1) for n, c in enumerate(chi["fcc1"])]

series = {(model, "chi"): [factorial(n)*c for n, c in enumerate(chi[model])] for model in chi}

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
