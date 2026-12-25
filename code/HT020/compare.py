"""Compare with Misguich, Bernu and Pierre, Phys. Rev. B 68, 113409 (2003), Eq. (2).

    C/(N k_B) = (3/8) (J1² + J2²) β² + ...
The paper has no J1 J2 term.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

C = {(run["J1"], run["J2"]): run["C"][2] for run in result}
coefficients = {"Cv J1^2": C[1, 0], "Cv J2^2": C[0, 1]}
print("coefficient of J1 J2:", C[1, 1] - C[1, 0] - C[0, 1])

for row in reference:
    calculated = coefficients[row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
