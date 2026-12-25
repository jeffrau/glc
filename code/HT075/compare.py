"""Compare with Nagao and Miyagi, Prog. Theor. Phys. 55, 21 (1976), Tables I and II.

Table I lists the moments M_2n(l) at distance l. They are "r" followed by l in reference.csv.
Table II lists the same moments after a Fourier transform, Eqs. (11)-(13), as a polynomial
    M_2n(κ) = Σ_l M_2n(l) e^{iκl} = Σ_m M_2nᵐ Xᵐ,  X = 2(1 - cos κ).
The coefficients M_2nᵐ are "X" followed by m. The power in reference.csv is 2n.
"""
import csv
import json
from numpy.polynomial import Polynomial

with open("result.json") as f:
    M = json.load(f)  # M[l][n] is M_2n(l)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# 2 cos(lκ) as polynomials in X, from 2 cos κ = 2 - X and
# 2 cos((l+1)κ) = 2 cos κ · 2 cos(lκ) - 2 cos((l-1)κ).
two_cos_kappa = Polynomial([2, -1])
two_cos = [Polynomial([2]), two_cos_kappa]
for l in range(1, 8):
    two_cos.append(two_cos_kappa*two_cos[l] - two_cos[l-1])

calculated = {}
for n in range(9):
    fourier = M[0][n] + sum(M[l][n]*two_cos[l] for l in range(1, 9))  # M(-l) = M(l)
    for k in range(n + 1):
        calculated[f"r{k}", 2*n] = M[k][n]
        calculated[f"X{k}", 2*n] = fourier.coef[k]

for row in reference:
    value = calculated[row["observable"], int(row["power"])]
    residual = value - int(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
