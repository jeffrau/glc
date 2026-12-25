"""Compare with Morita, J. Math. Phys. 13, 1428 (1972), Table III and Tables V-VIII.

The tables hold coefficients of the moments σ⁽²ⁿ⁾(R), Eqs. (2.3) and (3.5),
    σ⁽²ⁿ⁾(R) = Σ_l J∥²ˡ J⊥²ⁿ⁻²ˡ σ_2l⁽²ⁿ⁾(R),    σ_2l⁽²ⁿ⁾(R) = Σ_p σ_2l,p⁽²ⁿ⁾(R) [S(S+1)/3]ᵖ.
In reference.csv the power is 2n, J0, J2, ... stand for 2l = 0, 2, ..., and total is
the isotropic model, J∥ = J⊥ = 1. Table III is for spin 1/2 and has no expansion in p.
Entries printed as 137.08 + 3/7 are entered as that sum.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

spins = np.array([0.5, 1, 1.5])
ratios = np.array([0, 0.5, 1, 1.5])  # J∥/J⊥
u = spins*(spins + 1)/3

def moments(lattice, R, n, S):
    """σ⁽²ⁿ⁾(R) for spin S at each J∥/J⊥."""
    return np.array([result[lattice][f"S={S:g} J={J:g}"][R][n] for J in ratios])

def coefficients(x, y):
    """Coefficients of the polynomial through the points (x, y), lowest power first."""
    return np.linalg.solve(np.vander(x, increasing=True), y)

for row in reference:
    lattice, R, *p = row["model"].split(",")
    n = int(row["power"])//2

    # First the dependence on J∥/J⊥, for spin 1/2 or for one power p.
    if not p:
        curve = moments(lattice, R, n, 0.5)
    else:
        # The tables start at p = 1 for n = 0 and at p = 2 otherwise, and end at p = 4.
        # Divide by the lowest power. The rest is a quadratic, fixed by three spins.
        lowest = 2 if n else 1
        scaled = np.array([moments(lattice, R, n, S)/x**lowest for S, x in zip(spins, u)])
        curve = coefficients(u, scaled)[int(p[0].removeprefix("p")) - lowest]

    if row["observable"] == "total":
        calculated = curve[2]  # J∥ = J⊥
    else:
        # The first and the last commutator need J⊥, so 2l is at most 2n - 2, or 6 for n = 4.
        two_l = int(row["observable"].removeprefix("J"))
        calculated = coefficients(ratios**2, curve)[two_l//2]
    if not p:
        # Table III is graded as exact. Remove the rounding error.
        calculated = round(calculated, 6)

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
