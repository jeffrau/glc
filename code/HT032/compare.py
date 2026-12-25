"""Compare with Derzhko et al., Phys. Rev. B 101, 174426 (2020), Eqs. (B.1) and (B.2).

The paper prints d_n and c_n of
    c = Σ_n d_n βⁿ,  χ = Σ_n c_n βⁿ,
per spin, as fractions times Jⁿ and Jⁿ⁻¹. With J = 1 these are GLC's coefficients. The comparison
is exact, through β¹¹ for the specific heat and β¹⁰ for the susceptibility.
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
    calculated = Fraction(series[row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
