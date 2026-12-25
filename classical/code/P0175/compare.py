"""Compare with Camp and Van Dyke, Phys. Rev. B 11, 2579 (1975), Table I.

Eq. (2.5) defines h_n(s) by
    Σ_r <S_0 S_r> = (s(s+1)/3) Σ_n h_n(s) Kⁿ,  K = K(s).
Table I gives h_n as a polynomial in X = s(s+1). reference.csv holds these polynomials for
s = 1/2, 1 and 3/2, named by 2s ("sq3" is spin 3/2 on the square lattice).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

chi = {model: [Fraction(c) for c in coefficients] for model, coefficients in result.items()}

# Spin 1/2 on the fcc lattice was calculated for σ = ±1. With S = σ/2,
#     <S_0 S_r> = <σ_0 σ_r>/4  and  K S_i S_j = (K/4) σ_i σ_j.
chi["fcc1"] = [c / 4**(n+1) for n, c in enumerate(chi["fcc1"])]

series = {}
for model in chi:
    s = Fraction(int(model[-1]), 2)
    series[model, "chi"] = [3*c / (s*(s+1)) for c in chi[model]]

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
