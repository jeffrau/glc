"""Compare with Butera and Comi, Phys. Rev. B 56, 8212 (1997), Appendices A–D.

The paper prints the coefficients of βʳ through r = 21 for the susceptibility (A for sc, C for bcc)
and the second moment of the correlations (B for sc, D for bcc), Eqs. (3) and (4),
    χ = Σ_x <v(0)·v(x)>,  m₂ = Σ_x x² <v(0)·v(x)>,
with distances in units of the bond length. It has a formula for general N and explicit series for
N = 1, 2 and 3. "chi" and "mu" in reference.csv are the explicit series. "literal" is the general
formula for m₂ evaluated at N = 2 or 3, where it does not agree with the explicit series. It has two apparent
misprints. For r = 7 on both lattices the denominator Q₇ has N⁸ in place of N⁷, and for r = 9 on the bcc
lattice the numerator P₉ has 444350745664N in place of 444350745664N³. With these changes the two agree.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

vectors = {"sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]}
bond_squared = {"sc": 1, "bcc": 3}

series = {}
for name, run in result.items():
    lattice, N = name[:-1], int(name[-1])

    # v(0)·v(x) has N equal components.
    series[name, "chi"] = [N*Fraction(c) for c in run["T chi"]]

    if N == 1:
        # With v = 2Sᶻ, the correlation gains a factor of 4 and so does each power of β.
        m2 = [Fraction(0)]*11
        for d, correlation in run["correlations"]:
            x2 = Fraction(int(sum(np.dot(d, vectors[lattice])**2)), bond_squared[lattice])
            for r, c in enumerate(correlation):
                m2[r] += 4**(r+1) * x2 * Fraction(c)
    else:
        # χ(q) = Σ_x C(x) cos(q x₁) for each component, where x₁ is the coordinate along x. A path
        # of r bonds has |x₁| ≤ r on both lattices, so through β⁹ there are ten different cosines.
        # The ten angles q = πj/9 give the total weight of each |x₁|.
        steps = np.arange(10)
        weight = np.linalg.solve(np.cos(np.pi*np.outer(steps, steps)/9), run["T chi(q)"])
        # The three axes are equivalent, so x² sums to 3 x₁².
        m2 = N * 3*steps**2 @ weight / bond_squared[lattice]
    series[name, "mu"] = series[name, "literal"] = m2

for row in reference:
    calculated = Fraction(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
