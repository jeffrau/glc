"""Compare with Tucker, J. Phys. C 11, 4377 (1978).

Second and fourth moments: Eqs. (5)-(7) for model (a) and (20)-(24) for model (b) give
    ωⁿ = Σ_R exp(ik·R) <[H,[H,...[H, Sᵅ_R]...]] Sᵅ_0>
for any couplings. reference.csv holds their values for spin 1/2, concentrations 1/2, J = 2
and ħ = 1. The model name is lattice, model, G, H, L and k in eighths of the first
reciprocal vector. Eqs. (5)-(7) refer to Tucker, J. Phys. C 11, 3273 (1978) for diluted sites.

Sixth moments: Eqs. (46) and (47) for the isotropic chain and square lattice, model (a), as
sums of cosines. The models are d,0 for c = 1 and d,1 for c = 1/2, in d dimensions. The
observable xy is the coefficient of cos(x kx) cos(y ky). It collects both signs of x and y.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

sixth = {"1,0": "line c=1", "1,1": "line c=1/2", "2,0": "square c=1", "2,1": "square c=1/2"}

for row in reference:
    model, observable, power = row["model"], row["observable"], row["power"]
    if power == "6":
        x, y = observable
        R = x if model[0] == "1" else x + y
        calculated = result["n=6"][sixth[model]][R] * (1 if x == "0" else 2) * (1 if y == "0" else 2)
    else:
        calculated = result["n=2,4"][f"{model},{observable}"][power]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
