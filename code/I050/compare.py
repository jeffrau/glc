"""Compare with Oitmaa, Phys. Rev. B 108, 014414 (2023), Tables II and V.

The tables list the coefficients of λⁿ in the energy per spin over J1. "model" is the ordered
state and t:
    AF1, AF3        Table II, J2 = 0
    planes, tetra   Table V, J2 = 0.7 J1, where the paper calls them AF2a and AF2b
One value disagrees, λ⁸ for AF1 with t = 0.5, by just over half a unit in the last printed digit.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    t = float(row["model"].split(",")[1])
    calculated = result[row["model"]][n]
    # In the ordered state the term in t adds -t/2 to H0 and t/2 to V. The tables leave out
    # these constants: they start with the classical energy, and then zero.
    if n == 0:
        calculated += t/2
    elif n == 1:
        calculated -= t/2

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
