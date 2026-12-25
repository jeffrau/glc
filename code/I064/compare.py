"""Compare with Walker, Phys. Rev. 116, 1089 (1959), Eqs. (5)-(7).

The paper prints, in powers of β,
    E   E/NJ, Eq. (5)
    zz  the short-range order -(4/N) Σ_i <Sᶻ_i Sᶻ_i+1>, Eq. (6)
    M   twice the moment per spin on one sublattice, Eq. (7)
GLC gives the energy per spin in units of 2J, <Sᶻ_i Sᶻ_i+1> and the staggered moment. The β⁶ terms
of E and zz are zero because Eqs. (5) and (6) have none.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

factor = {"E": 2, "zz": -4, "M": 2}

for row in reference:
    name = row["observable"]
    calculated = factor[name]*Fraction(result[name][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
