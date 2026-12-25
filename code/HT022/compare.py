"""Compare with Fukushima et al., Phys. Rev. B 69, 174430 (2004), Eqs. (A1)-(A5).

The paper writes the coefficient of βⁿ as a polynomial in x = s(s+1), X = S(S+1) and D.
    Heat capacity:   C = Σ c_ij xⁱ Xʲ, with i and j from 1 to 5. It is symmetric in x and X.
    Susceptibility:  χ = g² χ_ss + 2gG χ_sS + G² χ_SS, each a sum of terms Dᵏ xⁱ Xʲ,
where χ_sS is the response of s to a field on S. Solve for the coefficients of each term.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

spins = [1/2, 1, 3/2, 2, 5/2]
anisotropies = [-1, 0, 1, 2]
X = np.array([S*(S+1) for S in spins])

coefficients = {}

C = np.zeros((12, 5, 5))
for run in result["heat"]:
    i, j = spins.index(run["s"]), spins.index(run["S"])
    C[:, i, j] = C[:, j, i] = run["C"]
# The inverse of the matrix Xⁱ turns values at the five spins into coefficients of Xⁱ.
powers = np.linalg.inv(X[:, None]**np.arange(1, 6))
for n in range(2, 12):
    c = powers @ C[n] @ powers.T
    for i in range(5):
        for j in range(i, 5):
            coefficients["C", f"x{i+1} X{j+1}", n] = c[i, j]

chi = np.zeros((2, 3, 5, 3, 5, 4))  # axis, pair of spins, power of β, s, S, D
for run in result["susceptibility"]:
    at = spins.index(run["s"]), spins.index(run["S"]), anisotropies.index(run["D"])
    for pair, name in enumerate(["ss", "sS", "SS"]):
        chi["xz".index(run["axis"]), pair, :, *at] = run["chi"][name]
chi[:, 1] *= 2  # the cross term 2gG
powers_x = np.linalg.inv(X[:3, None]**np.arange(3))
powers_X = np.linalg.inv(X[:, None]**np.arange(5))
powers_D = np.linalg.inv(np.array(anisotropies)[:, None]**np.arange(4.))
c = np.einsum("apnsSd,is,jS,kd->apnkij", chi, powers_x, powers_X, powers_D)
for (a, p, n, k, i, j), value in np.ndenumerate(c):
    coefficients["xz"[a], f"{['gg', 'gG', 'GG'][p]} D{k} x{i} X{j}", n] = value

published = {(row["model"], row["observable"], int(row["power"])) for row in reference}
print("largest coefficient of a term absent from the paper:",
      max(abs(c) for term, c in coefficients.items() if term not in published))

for row in reference:
    calculated = coefficients[row["model"], row["observable"], int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
