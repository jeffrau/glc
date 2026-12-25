"""Compare with Mason and Tucker, J. Phys. C 13, 837 (1980), Diagrams 1-3, pp. 838-840.

The paper prints the weight Γ of each diagram as a polynomial in X = S(S+1)/3, J_α and c_α.
Eq. (3) has the moment as (1/2ħ)ⁿ Σ Γ exp(ik·R), so with ħ = 1
    Γ = 2ⁿ × (part of the moment that uses every bond of the diagram).
reference.csv holds the printed polynomials evaluated at each S, J_x, J_y, J_z, c_x, c_y, c_z.
The observable D213 is Diagram 2 with initial site 1 and final site 3.

Two of the sixth moments disagree. Both agree if one printed sign changes:
    Diagram 1 (1-1), p. 839: 108X - 37 in place of 108X + 37. (1-2) has 108X - 37.
    Diagram 2 (1-1), p. 840: 96X - 19 in place of 96X + 19.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    n = int(row["power"])
    calculated = 2**n * result[row["model"]][row["observable"]][n//2 - 1]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
