"""Compare with Zheng, Oitmaa and Hamer, Phys. Rev. B 43, 8321 (1991).

Coefficients of xⁿ per site, for spin 1/2 (square_half) and spin 1 (square_one).

  energy         E0/N, Table I
  moment         staggered magnetization M⁺, Table I
  parallel       staggered longitudinal susceptibility -(1/N) ∂²E0/∂h², Table I
  mass           gap of one magnon, Table I
  perpendicular  uniform transverse susceptibility, Table II

At second order E0/N = -2S²x²/(8S - 1 - 2h) in the staggered field h: flipping the two spins
of a bond by one unit costs 8S - 1 - 2h, and there are two bonds per site. This gives
χ∥ = 4/27 for spin 1/2, as printed, and 16/343 for spin 1. The table has 160/343 there.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
