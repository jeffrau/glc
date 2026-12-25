"""Compare with Tucker and Walls, Solid State Commun. 15, 1141 (1974), p. 1142.

The paper gives the sixth moment for any J(R) and spin as five lattice sums of terms such as
J(R)⁴ J(A)² exp(ik·A). reference.csv has the coefficient of exp(ik·r) in the total, for the
models in reproduce.py. "0.5,fcc" with observable 211 is spin 1/2 and r = (2, 1, 1).

Five terms of the formula are wrong, and Tucker corrected them in Solid State Commun. 25, 367
(1978). With the corrections all 102 values agree. reference.csv keeps the values of the 1974
formula, and 56 of them disagree. The 12 values for the chain with nearest-neighbour exchange alone
agree, because the errors cancel or vanish there. The other 34 that agree are mostly at the largest
r, which the wrong terms do not reach.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
