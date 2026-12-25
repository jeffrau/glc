"""Compare with Tucker, J. Phys. C 11, 521 (1978), Eqs. (5)-(7).

The paper gives the moments summed over separations, for any J(R) and spin,
    ωⁿ = Σ_R M_n(R) exp(ik·R).
reference.csv holds the coefficients of exp(ik·R) in Eqs. (5)-(7), evaluated for the
couplings and concentrations in result.json, with X = S(S+1)/3 = 1/4 and ħ = 1.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
