"""Compare with Oitmaa and Zheng, J. Phys.: Condens. Matter 16, 8653 (2004), Tables 1-3.

The tables list integers, a multiplier times the coefficient of Kⁿ (K = |J|/kT) in
    kT χ  for the ferromagnet and  kT χ_s  for the antiferromagnet, per spin.
The multipliers are
    S = 1/2:  4ⁿ⁺¹ n!    for χ,   4ⁿ⁺¹ (n+1)!    for χ_s
    S = 1:    3ⁿ⁺¹ n!/2  for χ,   3ⁿ⁺¹ (n+1)!/2  for χ_s
    S = 3/2:  2ⁿ⁺² n!/5  for χ,   2ⁿ⁺³ (n+1)!/5  for χ_s
In reference.csv they are divided out. Its "power" is n + 1, the power of β in χ itself, so
the values are the coefficients that GLC returns. The model name is lattice_2S_field.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
