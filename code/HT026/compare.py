"""Compare with Gonzalez et al., Phys. Rev. B 107, 235151 (2023), Tables V-VIII.

The paper lists integers a_n and b_n for a cell of n_u spins, with K = J/T, Eq. (3),
    ln Z = ln 2 + (1/n_u) Σ a_n Kⁿ/(4ⁿ n!),   T χ = 1/4 + (1/(2 n_u)) Σ b_n Kⁿ/(4ⁿ n!),
both per spin. χ has one more power of 1/T than T χ.
"""
import csv
import json
from fractions import Fraction
from math import factorial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

spins_per_cell = {"sc": 1, "bcc": 1, "fcc": 1, "pyrochlore": 4, "ssc": 4}

for row in reference:
    n = int(row["power"])
    series = result[row["model"]]
    if row["observable"] == "a":
        coefficient, factor = series["log_partition"][n], 1
    else:
        coefficient, factor = series["susceptibility"][n+1], 2
    if row["model"] != "ssc":  # The semi-simple cubic series is floating point. The others are exact.
        coefficient = Fraction(coefficient)
    calculated = coefficient * factor * spins_per_cell[row["model"]] * 4**n * factorial(n)

    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
