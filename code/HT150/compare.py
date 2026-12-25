"""Compare with Reiter, Phys. Rev. B 5, 222 (1972), Eqs. (3.4) and (3.7).

With V²(q) = Σ_j exp[-iq·(r_i - r_j)] V_ij² and V⁴(q) the same sum for V_ij⁴,
    <ω²> = ⅔ S(S+1) D,  D = V²(0) - V²(q),
    <ω⁴> = [⅔ S(S+1)]² {D [2V²(0) + (3/2) D] - [V⁴(0) - V⁴(q)] [2 + 3/(4S(S+1))]}.
reference.csv has the values for V = 1. The model "bcc,2.5,012" is the bcc lattice, S = 5/2 and
q = (0 b1 + 1 b2 + 2 b3)/4, with primitive reciprocal lattice vectors. "power" is the moment.

At q = 0 the total spin is conserved and both moments are zero.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["power"]]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
