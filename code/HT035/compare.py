"""Compare with Shiroishi and Takahashi, Phys. Rev. Lett. 89, 117201 (2002), Tables I and II.

The tables list the integers α_n and β_n in
    C = Σ α_n/n! (J/4T)ⁿ  and  χ = (1/T) Σ β_n/(n+1)! (J/4T)ⁿ.
reference.csv has the coefficients of βⁿ at J = -1, and χ/4 in place of χ. The paper's field
couples to 2Sᶻ and GLC's to Sᶻ. β_n is at power n + 1.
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
