"""Compare with Lohmann, Schmidt and Richter, Phys. Rev. B 89, 014415 (2014), arXiv:1309.0940.

The paper gives the coefficients of βⁿ in the susceptibility χ and heat capacity C/k per spin
as polynomials in r = S(S + 1). reference.csv has their values from
    kagome_1, kagome_2, kagome_3      S = 1/2, 1, 3/2    Eqs. (C1), (C2)
    pyrochlore_S0.5, pyrochlore_S1    S = 1/2, 1         Eqs. (B1), (B2), β⁹ and β¹⁰ only
The arXiv file holds two versions of the paper. Equation numbers are those of the first. It
prints the ninth heat-capacity coefficient of the kagome lattice twice. The values here use
the one the authors mark "new", which is also the one in the second version.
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
    if isinstance(calculated, str):  # exact, for spin 1/2
        calculated = Fraction(calculated)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
