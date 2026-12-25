"""Compare with Schmidt, Lohmann and Richter, Phys. Rev. B 84, 104443 (2011).

The paper gives the coefficients of βⁿ in the susceptibility χ and heat capacity C/k per spin
as polynomials in r = S(S + 1). reference.csv has their values for
    heisenberg_chain   J1' = 1 and the other couplings 0, S = 1/2         Eqs. (B3), (B4)
    heisenberg_square  J1 = J1' = 1 and J2 = J2' = 0, S = 1/2             Eqs. (B1), (B2)
    j1j2_square        J1 = J1' = 1 and J2 = J2' = 1/2, S = 1/2           Eqs. (B1), (B2)
    pyrochlore_S       J = 1 and S = 0.5, 1, 1.5                          Eqs. (C1), (C2)
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    quantity = "C" if row["observable"] in ("C", "heat_capacity_over_kB") else "chi"
    calculated = result[row["model"]][quantity][int(row["power"])]
    if isinstance(calculated, str):  # exact, for spin-1/2 pyrochlore
        calculated = Fraction(calculated)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
