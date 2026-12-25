"""Compare with Rojas, de Souza, Corrêa Silva and Thomaz, Phys. Rev. B 72, 172414 (2005).

Eq. (3) gives the free energy per spin W(β) through β³, starting with -log(2S + 1)/β.
reference.csv has the coefficients of βW = -log Z, so each power is one higher than in W.
They are evaluated at J = 1 for these six models:
    xyz_chain_0 to 3   S = 1/2, 1, 3/2, 2   δ = 1/2,   Δ = 3/4,   h = 1/4,  D = -1/2
    xyz_chain_4 and 5  S = 1, 3/2           δ = -1/4,  Δ = -3/2,  h = 3/4,  D = 1
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = -result[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
