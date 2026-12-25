"""Compare with Rojas, de Souza, Corrêa Silva and Thomaz, Eur. Phys. J. B 46, 385 (2005).

Eqs. (B3)-(B10) give the free energy per spin as W(β) = -log(2S + 1)/β + Σ w_r βʳ, r = 0...6.
reference.csv has the coefficients of βW = -log Z, so each power is one higher than in W.
They are evaluated at J = 1, h = D = 0. The models xxz_chain_0 to 19 run over
S = 1/2, 1, 3/2, 2, 5/2 and, for each S, over Δ = 0, 1/2, -1, 3/2.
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
