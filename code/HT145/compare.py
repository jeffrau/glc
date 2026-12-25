"""Compare with Tucker, J. Phys. C 7, 4089 (1974), Eq. (8).

    <ω⁶> = (Ω₀⁶/4320) {80856 - 43452 a_k + 6900 a_k² - 600 b_k - 400 a_k³
             + 3 (1096 a_k - 2838 - 50 a_k²)/[S(S+1)] + 63 (3 - a_k)/[S(S+1)]²},
    Ω₀ = 2J √[S(S+1)] with ħ = 1,
    a_k = c_x + c_y + c_z,  b_k = c_x c_y + c_x c_z + c_y c_z,  c_x = cos(k_x a).
Here a is the distance between neighbours. reference.csv has the values for J = 1. The model
"2.5,012" is S = 5/2 and k = (2π/a) (0, 1, 2)/4.

At k = 0 the total spin is conserved and the moment is zero.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
