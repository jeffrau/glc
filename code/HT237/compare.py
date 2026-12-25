"""Compare with Rojas, de Souza and Thomaz, J. Math. Phys. 43, 1390 (2002), Eqs. (46)-(48).

Apart from -(log 2)/β, the paper prints the free energy per site
    W = -(h²/2 + Δ²/8 + t²/4) β + (h²Δ/2 - Δ/8) β²
        + [h⁴/12 - h²Δ²/4 + Δ⁴/192 - t⁴/32 + (h² + Δ²/6)/4] β³,
with t = 1, the coefficient of (σˣσˣ + σʸσʸ)/2. reference.csv has its values.

All β³ coefficients differ by 1/16, because the sign of t⁴/32 in Eq. (48) is a misprint. For
Δ = h = 0 the chain is free fermions with energies 2t cos k, and
    W = -(log 2)/β - <log cosh(βt cos k)>/β = -(log 2)/β - t²β/4 + t⁴β³/32,
where <> is the average over k. The text below Eq. (48) also has this term with a plus sign, as
J⁴β³/2 with t = 2J.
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
