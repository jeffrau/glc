"""Compare with Fukumoto, J. Phys. Soc. Jpn. 70, 1397 (2001).

  energy   ground-state energy per dimer, -3/4, Eq. (3)
  gap      energy Δsg of one triplet, Eq. (4)
  1n, 3n   interaction of two triplets on first and third neighbours. The coefficient of λⁿ is the
           prefactor of the sum of u_l u_l' in V_n, Eqs. (8), (11), (18) and (20). For first
           neighbours only the term in λ is compared, because later ones can depend on the choice
           of effective Hamiltonian. The paper's is not Hermitian from λ³ on, and GLC's is.

The λ⁴ term for third neighbours is +1/8 in Eq. (20) and -1/8 here. The paper also uses +1/8 for the
0.41 at λ = 0.63 in Fig. 11(a), which -1/8 makes 0.37. The author's earlier paper, J. Phys. Soc.
Jpn. 69, 2755 (2000), has -1/8. Its Table I gives λ²(32 + 48λ - 8λ² - 49λ³)/64.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

result["energy"] = [2*c for c in result["energy"]]  # GLC gives the energy per spin.
# GLC includes the field, which lowers the energy of one triplet. The gap Δsg does not have it.
result["gap"] = [result["triplet"][0] + result["field"], *result["triplet"][1:]]

for row in reference:
    calculated = result[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
