"""Compare with Blosser et al., Phys. Rev. B 100, 144406 (2019).

The paper gives the energy ε_0 of the triplet state with Sᶻ = 0 and ε_± of those with Sᶻ = ±1,
    Eq. (2)  isotropic ladder, all three equal
    Eq. (4)  ε_0 and Eq. (5)  ε_±, with rung anisotropy C
    Eq. (8)  ε_0 and Eq. (9)  ε_±, with leg anisotropy A and Dzyaloshinskii-Moriya coupling B.
A row is one term. AB2_cos1 with power 3, for example, is the coefficient of λ³ A B² cos k.
Terms without A, B or C are listed under Eq. (2), and all equations should share them. In print
the λ³ cos 3k term of Eq. (9) differs. It is listed as constant_cos3. The printed 1/64 is wrong,
because for A = B = 0 the three triplet states have the same energy and Eq. (2) gives 1/8.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Solve for the coefficient of each monomial from the runs at different A, B and C.
names = ["constant", "A", "A2", "A3", "B2", "AB2", "C", "C2", "C3"]
matrix = np.array([[1, A, A**2, A**3, B**2, A*B**2, C, C**2, C**3]
                   for A, B, C in ((run["A"], run["B"], run["C"]) for run in result)])

def terms(Sz):
    """Coefficients of cos(dk) λⁿ for each monomial, as {name: array[d, n]}."""
    cosines = np.array([run["hopping"][Sz] for run in result])
    cosines[:, 1:] *= 2  # Hops by d rungs in both directions give 2 t cos(dk).
    solution = np.linalg.solve(matrix, cosines.reshape(len(result), -1))
    return dict(zip(names, solution.reshape(cosines.shape)))

zero, one = terms("Sz=0"), terms("Sz=1")
energies = {"Eq2": zero, "Eq4": zero, "Eq8": zero, "Eq5": one, "Eq9": one}

for row in reference:
    name, d = row["observable"].split("cos")
    name = name.strip("_") or "constant"
    calculated = energies[row["model"]][name][int(d), int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
