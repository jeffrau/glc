"""Compare with Canosa, Rossignoli and Matera, Phys. Rev. B 81, 054415 (2010), pages 6 and 7,
which are pages 6 and 8 of arXiv:1008.4412.

For strong fields the paper gives, with w = (vᵒ_x - vᵒ_y)/(4b) and w' = (vᵒ_x + vᵒ_y)/(4b),
    C12 = |w| - (αw)²/2,  C23 = |αw| - w²/2,
    C13, C24 = |α w w' b/b_σ| - w² (1 + α²)/2,  where b_σ is the field on the two spins,
    M = <sᶻ> = -[1 - (1 + α)² w²]/2,  C_site = |(1 + α) w|,
for the concurrence of two spins, the magnetization, and the concurrence of one spin with the
rest. reference.csv has the coefficients of tⁿ at α = 3/4, χ = 1/2, bᵒ/bᵉ = 3, where w = t/8 and
w' = 3t/8. For M it leaves out the constant -1/2.

M and C_site do not agree. The printed M and C_site also contradict each other: Eq. (30),
C_site = √(1 - 4M²), turns the printed M into √2 |(1 + α) w|.
In perturbation theory a spin is flipped together with its partner in the dimer, with amplitude
w/2, or with its other neighbour, with amplitude αw/2. These two states are orthogonal, so the
probabilities add:
    M = -[1 - (1 + α²) w²/2]/2,  C_site = √(1 + α²) |w|,
in agreement with the calculation.
"""
import csv
import json
from fractions import Fraction
from math import sqrt
import numpy as np

with open("result.json") as f:
    result = {name: np.array(series) for name, series in json.load(f).items()}
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

calculated = {}
for pair in ["12", "23", "13", "24"]:
    # Eq. (27) for parallel spins, C = 2 [|<sˣsˣ - sʸsʸ>| - √((1/4 - <sᶻsᶻ>)² - (M_i - M_j)²/4)].
    # M is the same on all sites to order t², so to this order the root is 1/4 - <sᶻsᶻ>.
    C = 2*(result["xx-yy " + pair] + result["zz " + pair]) - [1/2, 0, 0]
    calculated["C" + pair, 1], calculated["C" + pair, 2] = C[1], C[2]

print("<sᶻ> on odd and even sites:", result["odd"], result["even"])
M = result["odd"]
calculated["M", 2] = M[2]
calculated["Csite", 1] = 2*sqrt(M[2])  # Eq. (30) with M = -1/2 + M[2] t²

for row in reference:
    value = calculated[row["observable"], int(row["power"])]
    residual = value - float(Fraction(row["source"]))
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
