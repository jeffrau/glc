"""Compare with Rushbrooke and Wood, Mol. Phys. 6, 409 (1963), Sec. 4.

The staggered susceptibility per spin, in units of g²μ_B², is
    χ' = (X/3kT) [1 + Σ a'_n (|J|/kT)ⁿ],  X = S(S+1).
The paper prints each a'_n as a polynomial in X, for example a'_2 = (2/3) X (20X - 1) for the
simple cubic lattice. reference.csv has their values at X = 3/4 (spin 1/2) and X = 2 (spin 1).
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    chi = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    S = float(row["model"].split(",")[1])
    n = int(row["power"])
    # χ' starts at 1/kT, so a'_n belongs to the power n + 1.
    calculated = chi[row["model"]][n+1] / (S*(S+1)/3)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
