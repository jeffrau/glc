"""Compare with Sur, Solid State Commun. 18, 755 (1976), Tables 1 and 2.

The tables give the coefficients σ of the moments
    μ_2k = Σ_l σ_2l J∥²ˡ   J⊥²ᵏ⁻²ˡ     on the same site (Table 1, l = 0 ... k),
    μ_2k = Σ_l σ_2l J∥²ˡ⁺¹ J⊥²ᵏ⁻²ˡ⁻¹   between neighbours (Table 2, l = 0 ... k-1).
In reference.csv the model is the distance r, the power is 2k and z4x6 means J∥⁴ J⊥⁶.

Three entries of the tenth moment in Table 1 disagree. GLC gives 10080, 24120 and 15936 where
the paper has 10081, 24118 and 15937. The differences cancel for J∥ = J⊥ and do not enter for
J∥ = 0 or J⊥ = 0, the three cases the paper checks.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

J_par = np.arange(6)
sigma = {}
for r in (0, 1):
    moments = np.array([result[str(J)][r] for J in J_par])
    use = J_par >= r  # Table 2 has a factor J∥, so leave out J∥ = 0.
    for k in range(r, 6):
        # With Pauli matrices H is (1/2) Σ σσ and each commutator gives integers.
        # The two factors S = σ/2 make 4μ an integer polynomial.
        fit = np.polynomial.polynomial.polyfit(
            J_par[use]**2, 4*moments[use, 2*k]/J_par[use]**r, k-r)
        for l, c in enumerate(np.rint(fit)):
            sigma[r, 2*k, 2*l+r] = c/4

for row in reference:
    power_of_J_par = int(row["observable"][1:].split("x")[0])
    calculated = sigma[int(row["model"]), int(row["power"]), power_of_J_par]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
