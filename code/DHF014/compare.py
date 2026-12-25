"""Compare with Zheng, Oitmaa and Hamer, Phys. Rev. B 65, 014408 (2001).

The columns headed "Néel" in the paper's tables, in powers of λ.
  energy       E0/(N J') per spin, Table I
  observable   staggered magnetization M per spin, 1/2 in the Néel state, Table III
orthogonal_j_0 has J/J' = 1.25 and orthogonal_j_1 has J/J' = 1.4. GLC gives both quantities
in the same units.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    # The tables go to λ¹². The calculation stops at λ¹⁰.
    reference = [row for row in csv.DictReader(f) if int(row["power"]) <= 10]

ratios = {"orthogonal_j_0": "1.25", "orthogonal_j_1": "1.4"}
quantities = {"energy": "energy", "observable": "M"}

for row in reference:
    series = result[ratios[row["model"]]][quantities[row["observable"]]]
    calculated = series[int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
