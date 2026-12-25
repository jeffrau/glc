"""Compare with Hutak, Phys. Rev. B 112, 104405 (2025), Eq. (2) and Table I.

The table lists the integers a_j and b_j in
    ln Z = ln 2 + θ²/2 + (1/6) [Σ_j a_j βʲ/((-4)ʲ j!) + θ² Σ_j b_j βʲ/((-4)ʲ j!)],  θ = βh/2.
reference.csv has the series that follow from them,
    C = β² ∂²(ln Z)/∂β²  and  χ = (1/β) ∂²(ln Z)/∂h²,
so a_j gives the coefficient of βʲ in C, and b_j that of βʲ⁺¹ in χ.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {"heat_capacity_over_kB": result["C"], "susceptibility": result["chi"]}

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
