"""Compare with Rojas, Corrêa Silva, de Souza and Thomaz, Physica A 356, 575 (2005), Appendix A.

Eq. (A1) is the free energy per rung, W = -(log 9)/β + Σ_n W_n βⁿ. Eqs. (A2)-(A8) print W_0 to W_6
as polynomials in J₀, g, J, Δ, d and h. reference.csv has their values for the nine sets of
couplings in reproduce.py. Since W = -(log Z)/β, W_n is minus the coefficient of βⁿ⁺¹ in log Z.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    log_Z = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = -log_Z[row["model"]][int(row["power"]) + 1]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
