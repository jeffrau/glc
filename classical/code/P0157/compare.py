"""Compare with Ferer and Velgakis, Phys. Rev. B 27, 314 (1983), Table I.

The table lists χ = Σ_r <S_0 S_r> and μ₂/χ, with μ₂ = Σ_r r² <S_0 S_r>, in powers of K.
Its spins have length √D, where D is the number of components. Going from unit
spins to length √D multiplies the coefficient of Kⁿ in <S_0 S_r> by Dⁿ⁺¹.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def divide(a, b):
    """Power series a/b."""
    c = []
    for n in range(len(a)):
        c.append((a[n] - sum(c[n-j]*b[j] for j in range(1, n+1))) / b[0])
    return c

series = {}
for model, D in [("tri_rot", 2), ("tri_xy", 3)]:
    chi = [D**(n+1) * Fraction(c) for n, c in enumerate(result[model]["T chi"])]
    mu2 = [0]*10
    for (x, y, _), correlation in result[model]["correlations"]:
        r2 = x*x + x*y + y*y  # Lattice vectors (1, 0) and (1/2, √3/2).
        for n, c in enumerate(correlation):
            mu2[n] += D**(n+1) * r2 * c
    series[model, "chi"] = chi
    series[model, "xi2"] = divide(mu2, chi)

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
