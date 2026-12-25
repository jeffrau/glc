"""Compare with Bühler, Elstner and Uhrig, Eur. Phys. J. B 16, 475 (2000), Appendix A.3.

The paper prints the numbers a_n in
    χ = (1/4T) Σ a_n/(n+1)! (J/4T)ⁿ  and  C = Σ a_n/n! (J/4T)ⁿ,  n = 0 to 24.
reference.csv has the coefficients of βⁿ in χ and in C at J = 1, so a_n of the susceptibility
is at power n + 1. Appendix A.1 prints the first 17 of each as fractions.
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
