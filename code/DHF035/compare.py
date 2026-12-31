"""Compare with Hamer, Oitmaa and Zheng, Phys. Rev. B 74, 174428 (2006), Table I.

Transverse Ising model on the triangular lattice at k = Γ = (0, 0), K = (4π/3, 0) and
M = (π, π/√3). The rows hold the coefficients of λⁿ in E, S_1p^xx and S_1p^yy for the disordered
phase, energies to n = 12 and weights to n = 10, and those of xⁿ = λ⁻ⁿ in E for the ordered phase. The table has only even powers
of x, because a half turn about z reverses its sign.

The ordered phase differs at n = 12, 14 and 16. At Γ an earlier paper of the same authors has
these coefficients to twelve digits: J. Phys. A 24, 2863 (1991), Table 1, where the gap is m = E/4
and the field is λ = x/4. They agree with this calculation to eleven digits.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

phases = {"triangular_field": "disordered", "triangular_ordered": "ordered"}
points = ["Gamma", "K", "M"]

for row in reference:
    observable, point = row["observable"].split()
    series = result[phases[row["model"]]][observable][points.index(point)]
    calculated = series[int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The exchange commutes with Sˣ, so in the disordered phase [H, Sˣ] = -2i Sʸ. Between the ground
# state and a state with energy E above it this gives 4 S^yy = E² S^xx, order by order in λ.
for point, E, xx, yy in zip(points, *result["disordered"].values()):
    product = np.convolve(np.convolve(E, E), xx)[:len(yy)]
    print(f"{point}: 4 Syy = E² Sxx within {max(abs(4*np.array(yy) - product)):.0e}")
