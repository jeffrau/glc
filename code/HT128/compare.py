"""Compare with Tucker, J. Phys. C 18, 885 (1985), Eqs. (4), (7) and (9).

The paper gives the longitudinal sixth moment for any couplings and concentrations, Eq. (4)
for diluted sites, (7) for diluted bonds and (9) for independent longitudinal and transverse
bonds. reference.csv holds their values for the spin-1/2 nearest-neighbour chain with J+ = 1
and ħ = 1. The model name is the kind of dilution, c+, c0, J0/J+ and q, with k = 2π/q. For
diluted sites and bonds the first number is c and the second has no meaning.

For independent bonds with c+ ≠ c0 every value disagrees. All of them agree if the J+(R)⁴ J0(R)²
term of Eq. (9) has -350 c+³ c0 in place of -350 c+ c0³. With the c+ c0 in front, the printed
term has four factors of c0 but only two of J0.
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
